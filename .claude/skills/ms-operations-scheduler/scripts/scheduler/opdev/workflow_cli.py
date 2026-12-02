"""Targeted recovery and primary review commands; protected by the normal task mutex."""
import json
import os
from pathlib import Path
import time

from opdev import lifecycle, workflow
from opdev.ownership import event
from opdev.store import connect
from opdev.util import digest, git, lock, resource_path, save

COMMANDS = {'recover', 'design-review', 'takeover', 'return-takeover', 'progress', 'configure-workflow-v2', 'approve-commit-policy', 'queue-probe', 'confirm-release'}


def arguments(commands):
    p = commands.add_parser('recover'); p.add_argument('task'); p.add_argument('--reason', required=True)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--fresh-category', action='append', default=[], choices=('pta','atk','native','api'))
    p = commands.add_parser('design-review'); p.add_argument('task')
    p.add_argument('--decision', choices=('approve', 'request-changes', 'refresh'), required=True)
    p.add_argument('--report'); p.add_argument('--reason', required=True)
    for cmd in ('takeover', 'return-takeover'):
        p = commands.add_parser(cmd); p.add_argument('task'); p.add_argument('--reason', required=True)
        p.add_argument('--report', required=True)
    p = commands.add_parser('approve-commit-policy'); p.add_argument('task')
    p.add_argument('--prefix', action='append', required=True); p.add_argument('--reason', required=True)
    p.add_argument('--report', required=True)
    p = commands.add_parser('queue-probe');p.add_argument('task');p.add_argument('--plan',required=True);p.add_argument('--reason',required=True)
    commands.add_parser('progress')
    p = commands.add_parser('configure-workflow-v2'); p.add_argument('--reason', required=True)
    p = commands.add_parser('confirm-release'); p.add_argument('task')
    p.add_argument('--report', required=True); p.add_argument('--reason', required=True)


def handle(args, config):
    if os.environ.get('OPDEV_TASK'):
        raise ValueError('operator worker cannot change its own recovery/review/ownership')
    db = connect(config['state'])
    fd = None
    try:
        if args.command == 'configure-workflow-v2':
            fd = lock(Path(config['state']) / 'scheduler.lock')
            if fd is None or db.execute("SELECT 1 FROM attempts WHERE state='running'").fetchone():
                raise ValueError('stop scheduler and wait for all workers before policy migration')
            import sqlite3
            backup = Path(config['state']) / 'upgrades' / ('workflow-v2-' + str(time.time_ns()))
            backup.mkdir(parents=True)
            save(backup / 'config.json', config)
            with sqlite3.connect(backup / 'state.sqlite') as target:
                db.backup(target)
            config['workflow_v2'] = True
            config['workflow_schema'] = 2
            config.setdefault('build_cache_options',{'ENABLE_TESTCASES':'OFF'})
            import sys
            config['stages']['probe']={'argv':[sys.executable,'-m','opdev.probe'],'timeout':900,'requires_device':True}
            config['limits']['probe']=config.get('agent_slots',1)
            for name in ('analyze', 'develop', 'review', 'triage'):
                if name in config['stages']:
                    config['stages'][name]['requires_device'] = False
            save(Path(config['state']) / 'config.json', config)
            with db:
                event(db, '_scheduler', 'workflow_upgraded', {'reason': args.reason, 'backup': str(backup), 'historical_tasks_resumed': False})
            return {'enabled': True, 'backup': str(backup), 'historical_tasks_resumed': False}
        if args.command == 'progress':
            return progress(config, db)
        row = db.execute('SELECT * FROM tasks WHERE id=?', (args.task,)).fetchone()
        if not row:
            raise ValueError('unknown task')
        task = dict(row)
        fd = lock(resource_path(config['locks'], 'task:' + json.loads(task['spec'])['worktree']))
        if fd is None or db.execute("SELECT 1 FROM attempts WHERE task_id=? AND state='running'", (args.task,)).fetchone():
            raise ValueError('task still has an active worker; wait for a safe boundary')
        root = lifecycle.root_for(config, task)
        if args.command == 'confirm-release':
            from opdev.thirdparty import confirm_release
            return confirm_release(config, db, task, args.report, args.reason)
        if args.command == 'queue-probe':
            stopped = task['status'] in ('blocked', 'awaiting_design') or (task['status'] == 'queued' and task['paused'])
            if not stopped or task['stage'] not in ('analyze','develop','triage','review','design_review'):
                raise ValueError('queue a probe only at a stopped operator boundary')
            plan=lifecycle.read_json(args.plan)
            if not plan or not plan.get('argv') or not plan.get('inputs') or not 1 <= plan.get('timeout',300) <= 600:
                raise ValueError('probe needs argv, hashed inputs and timeout 1..600')
            for ref in plan['inputs']:
                if not ref.get('sha256') or lifecycle.file_hash(ref['path'])!=ref['sha256']:
                    raise ValueError('probe input missing or changed')
            if 'probe' not in config['stages']:
                raise ValueError('configure-workflow-v2 must install the host probe stage')
            if plan.get('requires_artifact') and not task['artifact']:
                raise ValueError('probe requires an existing immutable artifact')
            return_stage='develop' if task['stage']=='design_review' else task['stage']
            note={'plan':plan,'revision':task['revision'],'source_commit':git(json.loads(task['spec'])['worktree'],'rev-parse','HEAD'),
                  'return_stage':return_stage,'reason':args.reason}
            save(root/'queued-probe.json',note)
            with db:
                db.execute("UPDATE tasks SET stage='probe',status='queued',paused=0,updated=? WHERE id=?",(time.time(),args.task))
                event(db,args.task,'probe_queued',note)
            return note
        if args.command == 'approve-commit-policy':
            report = Path(args.report).resolve()
            if not report.is_file() or not report.read_text().strip():
                raise ValueError('user-authorized exception needs a primary report')
            spec = json.loads(task['spec'])
            prefix = [git(spec['worktree'], 'rev-parse', sha+'^{commit}') for sha in args.prefix]
            commits = git(spec['worktree'], 'rev-list', '--reverse', spec['base']+'..HEAD').splitlines()
            if commits[:-1] != prefix:
                raise ValueError('approved prefix must match the actual chain before the operator commit')
            policy = {'expected_count':len(prefix)+1,'prefix':prefix}
            approval = root/'commit-policy-approval.json'
            note = {'operator':spec['operator'],'base_commit':spec['base'],'policy':policy,
                    'reviewer':'primary_agent','reason':args.reason,'report':str(report),'report_sha256':digest(report)}
            save(approval,note)
            spec['commit_policy']={**policy,'approval':{'path':str(approval),'sha256':digest(approval)}}
            document=lifecycle.read_json(root/'task.json',{})
            if document:
                document.setdefault('workflow_contract',{})['commit_policy']=spec['commit_policy']
                save(root/'task.json',document)
            with db:
                db.execute('UPDATE tasks SET spec=? WHERE id=?',(json.dumps(spec),args.task))
                event(db,args.task,'commit_policy_approved',note)
            return spec['commit_policy']
        if args.command == 'recover':
            plan = lifecycle.resume(config, db, args.task, args.reason, dry_run=True)
            if args.fresh_category and plan['to'] != 'test':
                raise ValueError('fresh-category only applies to test recovery')
            plan['fresh_categories'] = args.fresh_category
            if not args.dry_run:
                for kind in args.fresh_category:
                    checkpoint = root/'checkpoints'/(kind+'.json')
                    if checkpoint.is_file():
                        save(root/'checkpoints'/('invalidated-'+str(time.time_ns())+'-'+kind+'.json'),lifecycle.read_json(checkpoint))
                        checkpoint.unlink()
                lifecycle.resume(config, db, args.task, args.reason)
            return plan
        if args.command == 'design-review':
            if config.get('primary_review_scope') == 'pr_issue_format':
                raise ValueError('primary implementation review is disabled by pr_issue_format policy')
            if task['status'] != 'awaiting_design':
                raise ValueError('task is not awaiting implementation review')
            if args.decision == 'refresh':
                packet = lifecycle.read_json(root / 'design-review.json', {})
                workflow.design_packet(config, task, packet.get('resume_stage', 'build'))
                return lifecycle.read_json(root / 'design-review.json')
            if not args.report:
                raise ValueError('review report is required')
            if args.decision == 'approve':
                return workflow.approve_design(config, db, task, args.report, args.reason)
            report = Path(args.report).resolve()
            if not report.is_file() or not report.read_text().strip():
                raise ValueError('nonempty implementation review report is required')
            with db:
                db.execute("UPDATE tasks SET stage='develop',status='queued',last_error=?,updated=? WHERE id=?",
                           (json.dumps({'failure_kind':'implementation','summary':args.reason}),time.time(),args.task))
                event(db,args.task,'design_changes_requested',{'report':str(report),'reason':args.reason})
            return {'stage':'develop','session_preserved':True}
        report = Path(args.report).resolve()
        if not report.is_file() or not report.read_text().strip():
            raise ValueError('nonempty takeover/return report is required')
        if args.command == 'takeover':
            if task['status'] in ('done', 'taken_over'):
                raise ValueError('task cannot be taken over in this state')
            note = {'before':task, 'reason':args.reason, 'report':str(report), 'sha256':digest(report),
                    'session':lifecycle.read_json(root/'agent-session.json'), 'time':time.time()}
            save(root/'takeover.json',note)
            with db:
                db.execute("UPDATE tasks SET status='taken_over',updated=? WHERE id=?",(time.time(),args.task))
                event(db,args.task,'primary_takeover',note)
            return {'task':args.task,'status':'taken_over','builds_and_tests':'return to managed host stages; no untracked execution'}
        if task['status'] != 'taken_over':
            raise ValueError('task has no active takeover')
        note = lifecycle.read_json(root/'takeover.json')
        if note['session'] != lifecycle.read_json(root/'agent-session.json'):
            raise ValueError('operator session changed during takeover')
        head = git(json.loads(task['spec'])['worktree'], 'rev-parse', 'HEAD')
        changed = head != task['commit_sha']
        stage = 'check' if changed else note['before']['stage']
        status = 'queued' if changed else note['before']['status']
        with db:
            db.execute('UPDATE tasks SET status=?,stage=?,commit_sha=?,revision=revision+?,artifact=?,updated=? WHERE id=?',
                       (status,stage,head,int(changed),None if changed else task['artifact'],time.time(),args.task))
            event(db,args.task,'primary_return',{'reason':args.reason,'report':str(report),'sha256':digest(report),
                                               'source_changed':changed,'stage':stage,'session_preserved':True})
        return {'task':args.task,'stage':stage,'status':status,'session_preserved':True}
    finally:
        if fd is not None:
            os.close(fd)
        db.close()


def progress(config, db):
    result = []
    for row in db.execute('SELECT * FROM tasks ORDER BY created'):
        task = dict(row)
        item = {k: task[k] for k in ('id','stage','status','updated')}
        item['seconds_since_state_change'] = max(0, time.time()-task['updated'])
        attempt = db.execute("SELECT id,log,started FROM attempts WHERE task_id=? AND state='running' ORDER BY started DESC LIMIT 1", (task['id'],)).fetchone()
        if attempt:
            log = Path(attempt['log'])
            item['attempt'] = attempt['id']
            item['seconds_since_log_update'] = max(0,time.time()-(log.stat().st_mtime if log.exists() else attempt['started']))
            item['attention'] = 'inspect progress; quiet or missing log alone is not proof of a hang' if item['seconds_since_log_update'] > 600 else None
        spec=json.loads(task['spec'])
        item['waiting_dependencies']=[d for d in spec.get('depends_on',[]) if not db.execute("SELECT 1 FROM tasks WHERE id=? AND status='done'",(d,)).fetchone()]
        try:
            item['reason']=json.loads(task['last_error']) if (task.get('last_error') or '').startswith('{') else task.get('last_error')
        except ValueError:
            item['reason']=task.get('last_error')
        from opdev.owned_cli import status_fields
        try:
            status_fields(config,db,item)
        except (OSError,ValueError,KeyError,TypeError,AttributeError) as exc:
            item['display_warning']=str(exc)
        if task['status']=='awaiting_design': item['waiting_for']='primary implementation review'
        if task['status']=='awaiting_review': item['waiting_for']='primary final review'
        if task['status']=='taken_over': item['waiting_for']='primary takeover return'
        if task['status']=='awaiting_release': item['waiting_for']='primary integration into the authorized existing PR'
        result.append(item)
    actions = []
    shared = {}
    for item in result:
        if item['status'] in ('awaiting_review', 'awaiting_design', 'taken_over', 'awaiting_release'):
            actions.append({'task': item['id'], 'action': item.get('waiting_for'),
                            'waiting_seconds': round(item['seconds_since_state_change'])})
        reason = item.get('reason')
        if item['status'] == 'blocked':
            from opdev.failure import blocking_resolution
            failure = reason if isinstance(reason, dict) else {}
            resolution = blocking_resolution(item, failure)
            item['resolution'] = resolution
            item['waiting_for'] = resolution['action']
            actions.append({'task': item['id'], **resolution,
                            'failure_kind': failure.get('failure_kind', 'unclassified'),
                            'waiting_seconds': round(item['seconds_since_state_change'])})
        if item['status'] == 'blocked' and isinstance(reason, dict) and reason.get('failure_kind') in (
                'test_framework', 'test_adapter', 'acceptance_validator'):
            shared.setdefault(reason['failure_kind'], []).append(item['id'])
    actions.sort(key=lambda action: -action['waiting_seconds'])
    return {'tasks':result, 'primary_actions': actions, 'shared_test_blockers': shared,
            'event_cursor':db.execute('SELECT coalesce(max(seq),0) FROM events').fetchone()[0]}
