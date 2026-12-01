"""Operational commands for owned sessions; never edit production SQLite by hand."""
import json
import os
from pathlib import Path
import sys
import time
import sqlite3

from opdev.store import connect, rows
from opdev.util import git, lock, save
from opdev.ownership import enabled, event

COMMANDS={'configure-owned-sessions','final-review','events','ack-feedback'}


def arguments(commands):
    p=commands.add_parser('configure-owned-sessions')
    p.add_argument('--agents',type=int,default=8);p.add_argument('--build-slots',type=int,default=8)
    p.add_argument('--test-repo');p.add_argument('--test-branch',default='test/mint-pta-op-parity')
    p.add_argument('--reason',required=True)
    p=commands.add_parser('final-review');p.add_argument('task')
    p.add_argument('--decision',choices=('approve','request-changes','refresh'),required=True)
    p.add_argument('--report');p.add_argument('--reason',required=True)
    p.add_argument('--return-to',choices=('review','develop'),default='review')
    p=commands.add_parser('events');p.add_argument('--after',type=int,default=0);p.add_argument('--limit',type=int,default=100)
    p=commands.add_parser('ack-feedback');p.add_argument('task');p.add_argument('--report',required=True)


def handle(args,config):
    state=Path(config['state'])
    if args.command=='events':
        db=connect(state)
        try:
            result=rows(db,'SELECT * FROM events WHERE seq>? ORDER BY seq LIMIT ?', (args.after,max(1,min(args.limit,1000))))
            for row in result:row['payload']=json.loads(row['payload'])
            return {'events':result,'cursor':result[-1]['seq'] if result else args.after}
        finally:db.close()
    if os.environ.get('OPDEV_TASK'):raise ValueError('primary-Agent command cannot run inside an operator worker')
    if args.command=='configure-owned-sessions':
        fd=lock(state/'scheduler.lock')
        if fd is None:raise ValueError('stop scheduler before changing ownership model')
        db=None
        try:
            from opdev.scheduler import Scheduler
            scheduler=Scheduler(config);scheduler.recover();db=scheduler.db
            if db.execute("SELECT 1 FROM attempts WHERE state='running'").fetchone():raise ValueError('wait for active workers')
            if not 1<=args.agents<=8 or not 1<=args.build_slots<=8:raise ValueError('Agent/build slots must be 1..8')
            if db.execute('SELECT 1 FROM task_owners WHERE lane>=?',(args.agents,)).fetchone():raise ValueError('cannot renumber existing task owners')
            previous={k:config.get(k) for k in ('scheduling','agent_slots','build_slots','limits','test_assets')}
            slots=[str(state/'build-slots'/('slot-'+str(i))) for i in range(args.build_slots)]
            if any(r['lease_slot'] not in slots for r in rows(db,'SELECT lease_slot FROM task_owners WHERE lease_slot IS NOT NULL')):
                raise ValueError('cannot remove a leased build slot')
            if config.get('build_mode') not in ('slots','worktree'):raise ValueError('configure isolated builds first')
            backup = state / 'upgrades' / (str(time.time_ns()) + '-before-owned')
            backup.mkdir(parents=True)
            save(backup / 'config.json', config)
            with sqlite3.connect(backup / 'state.sqlite') as destination:
                db.backup(destination)
            config.update(scheduling='owned_sessions',agent_slots=args.agents,build_mode='slots',build_slots=slots,
                          max_active_tasks=args.agents+args.build_slots)
            config['limits']={**config['limits'],**{k:args.agents for k in ('analyze','develop','check','test','review','triage')},'build':args.build_slots}
            if args.test_repo:
                repo=Path(args.test_repo).resolve()
                git(repo,'rev-parse',args.test_branch+'^{commit}')
                config['test_assets']={'repo':str(repo),'branch':args.test_branch,
                                      'allowed_prefixes':['tests/st/pta_parity/']}
                config['stages']['test_assets']={'argv':[sys.executable,'-m','opdev.test_assets'],'timeout':600,'requires_device':False}
                config['limits']['test_assets']=1
            from opdev.sessions import adopt_history
            imported=adopt_history(config,db)
            audit={'action':args.command,'reason':args.reason,'previous':previous,
                   'agent_slots':args.agents,'build_slots':slots,'sessions':imported,'time':time.time()}
            save(state/'upgrades'/(str(time.time_ns())+'-owned-sessions.json'),audit)
            save(state/'config.json',config)
            return audit
        finally:
            if db is not None:db.close()
            if 'scheduler' in locals() and scheduler.ownership:scheduler.ownership.close()
            os.close(fd)
    if not enabled(config):raise ValueError('owned-session scheduling is not enabled')
    db=connect(state)
    # Shares the exact worktree mutex used by workers. Other tasks may continue.
    row=db.execute('SELECT spec,status FROM tasks WHERE id=?',(args.task,)).fetchone()
    if not row:db.close();raise ValueError('unknown task')
    from opdev.util import resource_path
    fd=lock(resource_path(config['locks'],'task:'+json.loads(row['spec'])['worktree']))
    if fd is None:db.close();raise ValueError('task still has an active worker')
    try:
        if args.command=='ack-feedback':
            report=Path(args.report).resolve()
            if not report.is_file() or not report.read_text().strip():raise ValueError('user-facing feedback report is required')
            path=state/'tasks'/args.task/'feedback.json';note=json.loads(path.read_text())
            note.update(status='reported',report=str(report));save(path,note)
            with db:event(db,args.task,'feedback_reported',{'report':str(report)})
            return {'task':args.task,'feedback':'reported'}
        from opdev.review import prepare_packet,decide
        if args.decision=='refresh':
            if row['status']!='awaiting_review':raise ValueError('task is not awaiting primary review')
            return prepare_packet(config,db,args.task)
        if not args.report:raise ValueError('--report is required for a final review decision')
        return decide(config,db,args.task,args.decision,args.report,args.reason,args.return_to)
    finally:os.close(fd);db.close()


def status_fields(config,db,task):
    if not enabled(config):return
    root=Path(config['state'])/'tasks'/task['id']
    binding=db.execute('SELECT lane,lease_slot,last_slot FROM task_owners WHERE task_id=?',(task['id'],)).fetchone()
    task['owner']=dict(binding) if binding else None
    session=root/'agent-session.json'
    if session.exists():
        data=json.loads(session.read_text());task['session']={k:data.get(k) for k in ('kind','session_id','state')}
    report=root/'feedback.json'
    task['feedback_pending']=report.exists() and json.loads(report.read_text()).get('status')=='pending_primary_report'
    if task['status']=='awaiting_design':task['waiting_for']='primary implementation review'
    elif task['status']=='taken_over':task['waiting_for']='primary takeover return'
    elif task['status']=='awaiting_review':task['waiting_for']='primary Agent final review'
    elif task['status']=='queued' and not binding:task['waiting_for']='eligible owner lane (new task only during compilation or idle)'
    elif task['status']=='queued' and binding:
        active=db.execute("SELECT t.id,t.stage FROM tasks t JOIN task_owners o ON t.id=o.task_id WHERE o.lane=? AND t.status='running' AND t.stage!='build'",(binding['lane'],)).fetchone()
        if active:task['waiting_for']='owner lane busy: '+active['id']+' / '+active['stage']
        elif task['stage']=='build' and not binding['lease_slot']:
            task['waiting_for']='exclusive build slot (held until operator done/blocked)'
