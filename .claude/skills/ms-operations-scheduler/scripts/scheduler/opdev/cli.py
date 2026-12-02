import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import signal
import sqlite3
import sys
import time

from opdev import config as configuration
from opdev.artifact import source_snapshot
from opdev.scheduler import eligible_devices
from opdev.store import connect, rows, submit
from opdev.util import alive, digest, git, lock, save


def initialize(config_path):
    config = configuration.load(config_path)
    state = Path(config['state'])
    config_file = state / 'config.json'
    if config_file.exists():
        raise ValueError('state already initialized; use its saved config')
    if Path(config['worktrees']).resolve() == Path(config['build_repo']).resolve():
        raise ValueError('development and build directories must differ')
    config['source_snapshots'] = {}
    config['input_hashes'] = {str(Path(p).resolve()): digest(p) for p in config.get('inputs', [])}
    # Pin the executable protocol and skill version used by this queue.
    for path in Path(__file__).parent.glob('*.py'):
        config['input_hashes'][str(path.resolve())] = digest(path)
    if config.get('skill'):
        skill = Path(config['skill'])
        for path in skill.rglob('*'):
            if path.is_file() and path.suffix in ('.py', '.md') and '__pycache__' not in path.parts:
                config['input_hashes'][str(path.resolve())] = digest(path)
    config['host_environment'] = {k: os.environ.get(k, '') for k in
        ('LD_LIBRARY_PATH', 'ASCEND_HOME_PATH', 'ASCEND_OPP_PATH', 'CONDA_PREFIX')}
    for name, source in config.get('sources', {}).items():
        if not name.isidentifier():
            raise ValueError('source name must be an identifier')
        config['source_snapshots'][name] = source_snapshot(state, name, source['repo'], source['commit'])
    if config.get('machine_profile'):
        from opdev.machine import runtime_defaults
        runtime_defaults(config)
    save(config_file, config)
    connect(state).close()
    return {'state': str(state), 'config': str(config_file)}


def parity_retry_cause(error, logs):
    """Only a verified old PTA-all-green gate may reclassify environment triage."""
    if error.get('failure_kind') in ('shared_mechanism', 'test_adapter'):
        return True
    return error.get('failure_kind') == 'environment' and any(
        'original PTA baseline is incomplete or failed' in path.read_text(errors='replace')
        for path in logs)


def failed_test_logs(state, task, attempt_id):
    """Logs from this attempt only, including the task runner's external receipt."""
    attempt = state / 'attempts' / attempt_id
    logs = list(attempt.rglob('*.log'))
    task_dir = state / 'tasks' / task
    for receipt_path in (task_dir / 'runs').glob('*-pta.json'):
        receipt = json.loads(receipt_path.read_text())
        for command in receipt.get('commands', []):
            if not any(str(attempt) in str(arg) for arg in command.get('argv', [])):
                continue
            log = (task_dir / command['log']).resolve()
            if log.is_relative_to(task_dir.resolve()) and log.is_file():
                logs.append(log)
    return logs


def guard_native_task_command(config, args):
    """Native recovery shortcuts must not mutate a third-party task's protocol."""
    native_only = {'recover-develop-git', 'recover-develop-scope', 'retry-environment-build',
                   'retry-build-inputs', 'retry-test-inputs', 'retry-test-parity-update',
                   'retry-test-source', 'retry-test-runtime', 'retry-test-local-registry',
                   'retry-test-memory', 'retry-test-registry-schema', 'design-review', 'final-review'}
    if args.command not in native_only or not getattr(args, 'task', None):
        return
    path = Path(config['state']) / 'state.sqlite'
    with sqlite3.connect('file:' + str(path) + '?mode=ro', uri=True) as db:
        row = db.execute('SELECT spec FROM tasks WHERE id=?', (args.task,)).fetchone()
    if row and json.loads(row[0]).get('task_kind') == 'thirdparty':
        raise ValueError('native-only task command ' + args.command +
                         '; thirdparty tasks use recover/resume/revise/queue-probe and local_ready integration')


def upgrade_engine(config, reason, allow_new=(), skill=None, dry_run=False):
    """Upgrade pinned code/skill inputs without touching tasks or old evidence."""
    state = Path(config['state'])
    fd = lock(state / 'scheduler.lock')
    if fd is None:
        raise ValueError('stop the scheduler before upgrading the engine')
    db = None
    try:
        db = connect(state)
        if db.execute("SELECT 1 FROM attempts WHERE state='running'").fetchone():
            raise ValueError('wait for all active workers before upgrading the engine')
        updated = dict(config)
        if skill is not None:
            skill = Path(skill).expanduser().resolve()
            if not all((skill / p).is_file() for p in ('SKILL.md', 'scripts/operator_task.py')):
                raise ValueError('operator skill requires SKILL.md and scripts/operator_task.py')
            updated['skill'] = str(skill)
        engine = Path(__file__).resolve().parent
        old = dict(config['input_hashes'])
        current = {str(p.resolve()): digest(p) for p in engine.glob('*.py')}
        current.update({str(Path(p).resolve()): digest(p) for p in config.get('inputs', [])})
        skill_inputs = {}
        if updated.get('skill'):
            skill_inputs = {str(p.resolve()): digest(p) for p in Path(updated['skill']).rglob('*')
                            if p.is_file() and p.suffix in ('.py', '.md') and '__pycache__' not in p.parts}
            current.update(skill_inputs)
        added = set(current) - set(old)
        explicit_skill = set(skill_inputs) if skill is not None else set()
        allowed = {str(Path(p).resolve()) for p in allow_new}
        roots = [engine] + ([Path(updated['skill']).resolve()] if updated.get('skill') else [])
        if added - explicit_skill != allowed or any(
                not any(Path(p).is_relative_to(root) for root in roots) for p in allowed):
            raise ValueError('engine input set changed; name each reviewed new engine file with --allow-new')
        hashes = dict(old)
        if skill is not None and config.get('skill'):
            old_root = Path(config['skill']).resolve()
            # Only the explicitly replaced skill is retired; do not drop arbitrary inputs.
            hashes = {p: h for p, h in hashes.items() if not Path(p).is_relative_to(old_root)}
        hashes.update(current)
        missing = [p for p in hashes if not Path(p).is_file()]
        if missing:
            raise ValueError('pinned inputs missing; explicitly replace a renamed skill with --skill')
        audit = {'reason': reason, 'time': time.time(), 'old': old, 'new': hashes,
                 'added': sorted(set(hashes) - set(old)), 'removed': sorted(set(old) - set(hashes)),
                 'old_skill': config.get('skill'), 'skill': updated.get('skill'), 'tasks_resumed': False}
        result = {k: audit[k] for k in ('added', 'removed', 'old_skill', 'skill', 'tasks_resumed')}
        result.update(updated=sum(old.get(p) != h for p, h in hashes.items()), reason=reason, dry_run=dry_run)
        if not dry_run:
            backup = state / 'upgrades' / ('engine-' + str(time.time_ns()))
            backup.mkdir(parents=True)
            save(backup / 'config.json', config)
            with sqlite3.connect(backup / 'state.sqlite') as destination:
                db.backup(destination)
            updated['input_hashes'] = hashes
            audit['backup'] = str(backup)
            save(backup / 'upgrade.json', audit)
            save(backup.with_suffix('.json'), audit)
            save(state / 'config.json', updated)
            result['backup'] = str(backup)
        return result
    finally:
        if db is not None:
            db.close()
        os.close(fd)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Operator pipeline: independent revisions, task builds, isolated runtime')
    parser.add_argument('--machine',type=Path,help='portable machine YAML; activates configured local environment')
    parser.add_argument('--state', type=Path, default=Path.home() / '.local/state/opdev')
    commands = parser.add_subparsers(dest='command', required=True)
    from opdev import owned_cli, workflow_cli, machine_cli
    owned_cli.arguments(commands)
    workflow_cli.arguments(commands)
    machine_cli.arguments(commands)
    p = commands.add_parser('init');p.add_argument('config',nargs='?')
    p = commands.add_parser('submit');p.add_argument('tasks')
    p = commands.add_parser('start');p.add_argument('--background', action='store_true');p.add_argument('--until-idle', action='store_true')
    commands.add_parser('status')
    commands.add_parser('stop')
    p = commands.add_parser('upgrade-engine');p.add_argument('--reason', required=True)
    p.add_argument('--allow-new', action='append', default=[], help='exact reviewed engine file to add to the pinned input set')
    p.add_argument('--skill', type=Path, help='explicitly replace a renamed/reinstalled operator skill')
    p.add_argument('--dry-run', action='store_true', help='preview the input upgrade without applying it')
    p = commands.add_parser('configure-worktree-build');p.add_argument('--parallel', type=int, default=4)
    p.add_argument('--reason', required=True)
    p = commands.add_parser('configure-develop-npu');p.add_argument('--reason', required=True)
    p = commands.add_parser('configure-build-slots');p.add_argument('--count', type=int, default=4)
    p.add_argument('--reason', required=True)
    p = commands.add_parser('recover-develop-git');p.add_argument('task')
    p = commands.add_parser('recover-develop-scope');p.add_argument('task')
    p = commands.add_parser('retry-environment-build');p.add_argument('task');p.add_argument('--reason', required=True)
    p = commands.add_parser('retry-agent');p.add_argument('task');p.add_argument('--attempt', required=True)
    p.add_argument('--kind', choices=('codex', 'opencode'), required=True)
    p.add_argument('--reason', required=True)
    p = commands.add_parser('retry-build-inputs');p.add_argument('task');p.add_argument('--reason', required=True)
    p.add_argument('--signature', required=True, help='exact text in the latest failed build log')
    p = commands.add_parser('upgrade-source');p.add_argument('name');p.add_argument('commit');p.add_argument('--reason', required=True)
    p = commands.add_parser('retry-test-source');p.add_argument('task');p.add_argument('--reason', required=True)
    p = commands.add_parser('retry-test-parity-update');p.add_argument('task');p.add_argument('--reason', required=True)
    p = commands.add_parser('retry-test-inputs');p.add_argument('task');p.add_argument('--reason', required=True)
    p = commands.add_parser('retry-test-runtime');p.add_argument('task');p.add_argument('--reason', required=True)
    p = commands.add_parser('retry-test-local-registry');p.add_argument('task');p.add_argument('--reason', required=True)
    p = commands.add_parser('retry-test-memory');p.add_argument('task');p.add_argument('--reason', required=True)
    p = commands.add_parser('retry-test-registry-schema');p.add_argument('task');p.add_argument('--reason', required=True)
    for name in ('quarantine-device', 'restore-device'):
        p = commands.add_parser(name);p.add_argument('device', type=int);p.add_argument('--reason', required=True)
    for name in ('inspect', 'pause', 'resume'):
        p = commands.add_parser(name);p.add_argument('task')
    p = commands.add_parser('revise');p.add_argument('task');p.add_argument('--reason', required=True)
    args = parser.parse_args(argv)
    try:
        if args.command=='machine-check':
            from opdev.machine import check
            result=check(args.config,args.runtime)
            print(json.dumps(result,ensure_ascii=False,indent=2));return 0 if result['passed'] else 2
        profile=args.machine or (Path(args.config) if args.command=='machine-apply' else None)
        if profile:
            from opdev import machine
            compiled=configuration.load(profile)
            os.environ.update(machine.activate(compiled));args.state=Path(compiled['state'])
            if args.command=='init' and not args.config:args.config=str(profile)
        if args.command == 'init':
            if not args.config:raise ValueError('init needs a config or --machine PROFILE')
            print(json.dumps(initialize(args.config), indent=2));return 0
        state = args.state.resolve()
        config = json.loads((state / 'config.json').read_text())
        guard_native_task_command(config, args)
        if Path(config['state']).resolve() != state:
            raise ValueError('state/config path mismatch')
        if args.command=='machine-export':
            print(json.dumps(machine_cli.export(config,args.output),ensure_ascii=False,indent=2));return 0
        if args.command=='machine-apply':
            print(json.dumps(machine_cli.apply(config,args.config,args.reason),ensure_ascii=False,indent=2));return 0
        if args.command=='start' and args.machine:
            if config.get('machine_profile',{}).get('sha256')!=compiled['machine_profile']['sha256']:
                raise ValueError('Machine YAML changed; stop service and run machine-apply before starting')
        if args.command in workflow_cli.COMMANDS:
            print(json.dumps(workflow_cli.handle(args, config), ensure_ascii=False, indent=2));return 0
        if args.command in owned_cli.COMMANDS:
            print(json.dumps(owned_cli.handle(args, config), ensure_ascii=False, indent=2));return 0
        if args.command == 'retry-agent':
            fd = lock(state / 'scheduler.lock')
            if fd is None:
                raise ValueError('stop the scheduler before retrying an agent')
            db = None
            try:
                from opdev.scheduler import Scheduler
                scheduler = Scheduler(config)
                scheduler.recover()
                db = scheduler.db
                if db.execute("SELECT 1 FROM attempts WHERE state='running'").fetchone():
                    raise ValueError('wait for all active workers before switching agent')
                row = db.execute('SELECT * FROM tasks WHERE id=?', (args.task,)).fetchone()
                attempt = db.execute('SELECT * FROM attempts WHERE id=? AND task_id=?',
                                     (args.attempt, args.task)).fetchone()
                if not row or not attempt or row['status'] != 'blocked':
                    raise ValueError('retry requires a blocked task and its failed agent attempt')
                if (attempt['revision'] != row['revision'] or attempt['state'] not in ('failed', 'blocked')
                        or attempt['stage'] not in ('analyze', 'develop', 'review', 'triage')):
                    raise ValueError('attempt is not a failed agent stage of the current revision')
                error = json.loads(row['last_error'])
                if error.get('attempt') != args.attempt:
                    if row['stage'] != 'triage':
                        raise ValueError('attempt is not the current failure')
                    handoff = state / 'attempts' / error['attempt'] / 'handoff.json'
                    previous = json.loads(json.loads(handoff.read_text())['previous_error'])
                    if previous.get('attempt') != args.attempt:
                        raise ValueError('triage does not refer to the requested failed attempt')
                from opdev.agent import transport_failure
                logs = [state / 'attempts' / args.attempt / name
                        for name in ('opencode.log', 'codex.log')]
                transport = any(log.is_file() and transport_failure(log) for log in logs)
                failure = json.loads(attempt['result'] or '{}')
                if not transport and failure.get('failure_kind') != 'agent_transport':
                    raise ValueError('no terminal model transport failure in the selected attempt')
                session_path = state / 'tasks' / args.task / 'agent-session.json'
                if config.get('scheduling') == 'owned_sessions' and session_path.exists():
                    session = json.loads(session_path.read_text())
                    if session.get('kind') != args.kind:
                        raise ValueError('cannot silently replace an owned session with another Agent kind')
                if row['commit_sha']:
                    worktree = json.loads(row['spec'])['worktree']
                    if git(worktree, 'rev-parse', 'HEAD') != row['commit_sha']:
                        raise ValueError('task source commit changed since the failed attempt')
                audit = {'action': 'retry-agent', 'task': args.task, 'attempt': args.attempt,
                         'revision': row['revision'], 'previous_stage': row['stage'],
                         'restart_stage': attempt['stage'], 'previous_agent': config.get('agent'),
                         'agent': {'kind': args.kind}, 'reason': args.reason, 'time': time.time()}
                save(state / 'tasks' / args.task / ('agent-retry-' + str(time.time_ns()) + '.json'), audit)
                config['agent'] = audit['agent']
                save(state / 'config.json', config)
                with db:
                    db.execute("UPDATE tasks SET stage=?,status='queued',paused=0,updated=? WHERE id=?",
                               (attempt['stage'], time.time(), args.task))
                print(json.dumps(audit, ensure_ascii=False));return 0
            finally:
                if db is not None:
                    db.close()
                os.close(fd)
        if args.command in ('quarantine-device', 'restore-device'):
            fd = lock(state / 'scheduler.lock')
            if fd is None:
                raise ValueError('stop the scheduler before changing eligible devices')
            try:
                if args.device not in {x['id'] for x in config['devices']}:
                    raise ValueError('device is not configured')
                old = sorted(set(config.get('quarantined_devices', [])))
                new = set(old)
                if args.command == 'quarantine-device':
                    new.add(args.device)
                else:
                    new.discard(args.device)
                config['quarantined_devices'] = sorted(new)
                audit = {'action':args.command,'device':args.device,'old':old,'new':config['quarantined_devices'],
                         'reason':args.reason,'time':time.time()}
                save(state/'upgrades'/(str(time.time_ns())+'-device.json'),audit)
                save(state/'config.json',config)
                print(json.dumps(audit));return 0
            finally:
                os.close(fd)
        if args.command == 'upgrade-engine':
            print(json.dumps(upgrade_engine(config, args.reason, args.allow_new,
                                            args.skill, args.dry_run), ensure_ascii=False))
            return 0
        if args.command == 'configure-develop-npu':
            fd = lock(state / 'scheduler.lock')
            if fd is None:
                raise ValueError('stop the scheduler before changing development device access')
            try:
                from opdev.scheduler import Scheduler
                scheduler = Scheduler(config)
                scheduler.recover()
                running = scheduler.db.execute("SELECT count(*) FROM attempts WHERE state='running'").fetchone()[0]
                scheduler.db.close()
                if running:
                    raise ValueError('wait for all active workers before changing development device access')
                if not config['devices']:
                    raise ValueError('configure at least one device before enabling development probes')
                old = config['stages']['develop'].get('requires_device', False)
                if old:
                    raise ValueError('development already requires a device')
                config['stages']['develop']['requires_device'] = True
                audit = {'action': 'configure-develop-npu', 'old': old, 'new': True,
                         'devices': config['devices'], 'reason': args.reason, 'time': time.time()}
                save(state / 'upgrades' / (str(time.time_ns()) + '-develop-npu.json'), audit)
                save(state / 'config.json', config)
                print(json.dumps(audit));return 0
            finally:
                os.close(fd)
        if args.command == 'configure-build-slots':
            fd = lock(state / 'scheduler.lock')
            if fd is None:
                raise ValueError('stop the scheduler before changing build checkout layout')
            try:
                from opdev.scheduler import Scheduler
                scheduler = Scheduler(config)
                scheduler.recover()
                running = scheduler.db.execute("SELECT count(*) FROM attempts WHERE state='running'").fetchone()[0]
                scheduler.db.close()
                if running:
                    raise ValueError('wait for all active workers before changing build checkout layout')
                if config.get('build_mode') != 'worktree':
                    raise ValueError('build slots require existing isolated worktree build mode')
                if not 1 <= args.count <= 16:
                    raise ValueError('build slot count must be 1..16')
                old = {'build_mode': config['build_mode'], 'build_limit': config['limits']['build']}
                root = state / 'build-slots'
                config['build_mode'] = 'slots'
                config['build_slots'] = [str(root / ('slot-' + str(i))) for i in range(args.count)]
                config['limits']['build'] = args.count
                audit = {'action': 'configure-build-slots', 'old': old,
                         'new': {'build_mode': 'slots', 'build_slots': config['build_slots']},
                         'reason': args.reason, 'time': time.time()}
                save(state / 'upgrades' / (str(time.time_ns()) + '-build-slots.json'), audit)
                save(state / 'config.json', config)
                print(json.dumps(audit));return 0
            finally:
                os.close(fd)
        if args.command == 'configure-worktree-build':
            fd = lock(state / 'scheduler.lock')
            if fd is None:
                raise ValueError('stop the scheduler before changing build mode')
            try:
                from opdev.scheduler import Scheduler
                scheduler = Scheduler(config)
                scheduler.recover()  # Reconcile completed workers without dispatching another stage.
                running = scheduler.db.execute("SELECT count(*) FROM attempts WHERE state='running'").fetchone()[0]
                if running:
                    scheduler.db.close()
                    raise ValueError('wait for active workers before changing build mode')
                if not 1 <= args.parallel <= 16:
                    raise ValueError('parallel operator slots must be 1..16')
                if config.get('build_mode') == 'worktree':
                    raise ValueError('worktree build mode is already configured')
                if not Path(config['artifact']['source']).is_relative_to(config['build_repo']):
                    raise ValueError('artifact source is outside build_repo template')
                old = {'build_mode': config.get('build_mode', 'shared'),
                       'max_active_tasks': config['max_active_tasks'],
                       'limits': dict(config['limits'])}
                config['build_mode'] = 'worktree'
                config['max_active_tasks'] = args.parallel
                config['build_backlog'] = args.parallel
                for stage in ('analyze', 'develop', 'check'):
                    config['limits'][stage] = args.parallel
                config['limits']['build'] = args.parallel
                if config.get('runtime') == 'mindspore' and 'admit' not in config['stages']:
                    config['stages']['admit'] = {'argv': [config.get('python', sys.executable),
                                                          '-m', 'opdev.admission'],
                                                  'requires_device': True, 'timeout': 2400}
                    config['limits']['admit'] = min(2, args.parallel)
                # Existing tasks may already be past the new admission gate. Hold them
                # until their operator evidence has been reviewed under this flow.
                with scheduler.db:
                    legacy = rows(scheduler.db, "SELECT id FROM tasks WHERE status!='done'")
                    scheduler.db.execute("UPDATE tasks SET paused=1 WHERE status!='done'")
                scheduler.db.close()
                audit = {'action': 'configure-worktree-build', 'old': old,
                         'new': {'build_mode': 'worktree', 'max_active_tasks': args.parallel,
                                 'limits': dict(config['limits'])},
                         'paused_legacy_tasks': [item['id'] for item in legacy],
                         'reason': args.reason, 'time': time.time()}
                save(state / 'upgrades' / (str(time.time_ns()) + '-build-mode.json'), audit)
                save(state / 'config.json', config)
                print(json.dumps(audit));return 0
            finally:
                os.close(fd)
        if args.command in ('recover-develop-git', 'recover-develop-scope'):
            fd = lock(state / 'scheduler.lock')
            if fd is None:
                raise ValueError('stop the scheduler before recovering a development commit')
            try:
                db = connect(state)
                row = db.execute('SELECT * FROM tasks WHERE id=?', (args.task,)).fetchone()
                if not row or row['stage'] != 'develop' or row['status'] != 'blocked':
                    raise ValueError('task is not blocked in develop')
                reason = json.loads(row['last_error'] or '{}')
                if args.command == 'recover-develop-git':
                    if (reason.get('failure_kind') != 'environment' or
                            not any(text in reason.get('summary', '') for text in ('index.lock', 'Git 元数据'))):
                        raise ValueError('not a Git metadata permission failure')
                elif (reason.get('failure_kind') != 'unclassified' or
                      "agent changes outside declared operator scope: ['mem_peak.txt', 'tests_mark_info.txt']" != reason.get('summary')):
                    raise ValueError('not the verified pytest report scope contamination')
                spec = json.loads(row['spec'])
                from opdev.worker import commit_development
                task_file = state / 'tasks' / args.task / 'task.json'
                for filename in ('test-plan.json', 'build-evidence.json'):
                    if not (task_file.parent / filename).is_file():
                        raise ValueError('development evidence missing: ' + filename)
                if args.command == 'recover-develop-scope':
                    worktree = Path(spec['worktree'])
                    scope = set(json.loads(task_file.read_text()).get('scope', {}))
                    raw = subprocess.check_output(['git', '-C', str(worktree), 'status', '--porcelain', '-z'])
                    changed = {os.fsdecode(item[3:]) for item in raw.split(b'\0') if item}
                    reports = {'mem_peak.txt', 'tests_mark_info.txt'}
                    if changed - scope != reports:
                        raise ValueError('worktree side effects differ from verified pytest reports')
                    backup = task_file.parent / 'side-effects' / reason['attempt']
                    backup.mkdir(parents=True, exist_ok=False)
                    for filename in sorted(reports):
                        source = worktree / filename
                        if not source.is_file() or source.is_symlink():
                            raise ValueError('pytest report is missing or not a regular file: ' + filename)
                        shutil.copy2(source, backup / filename)
                        source.unlink()
                commit = commit_development(Path(spec['worktree']), dict(row), spec, task_file)
                audit = {'task': args.task, 'old_attempt': reason.get('attempt'),
                         'commit': commit, 'recovered_at': time.time(),
                         'reason': ('host worker committed agent-authored source within declared scope'
                                    if args.command == 'recover-develop-git' else
                                    'saved pytest reports outside source scope and committed operator source')}
                save(task_file.parent / 'host-commit-recovery.json', audit)
                with db:
                    changed = db.execute("UPDATE tasks SET stage='check',status='queued',revision=revision+1,commit_sha=?,artifact=NULL,updated=?,last_error=NULL WHERE id=? AND stage='develop' AND status='blocked'",
                                         (commit,time.time(),args.task)).rowcount
                    if changed != 1:
                        raise ValueError('task changed during recovery')
                db.close()
                print(json.dumps(audit,ensure_ascii=False));return 0
            finally:
                os.close(fd)
        if args.command == 'retry-environment-build':
            fd = lock(state / 'scheduler.lock')
            if fd is None:
                raise ValueError('stop the scheduler before retrying a build')
            try:
                db = connect(state)
                row = db.execute('SELECT * FROM tasks WHERE id=?', (args.task,)).fetchone()
                if not row or row['status'] not in ('queued', 'blocked') or row['stage'] not in ('triage', 'build'):
                    raise ValueError('task is not waiting after a failed build')
                previous = db.execute("SELECT * FROM attempts WHERE task_id=? AND stage='build' ORDER BY started DESC LIMIT 1",
                                      (args.task,)).fetchone()
                if not previous or previous['state'] != 'failed' or previous['revision'] != row['revision']:
                    raise ValueError('no failed build for this exact revision')
                build_log = Path(state / 'tasks' / args.task / 'runs')
                receipts = sorted(build_log.glob('*-build.json'))
                if not receipts:
                    raise ValueError('missing original build receipt')
                receipt = json.loads(receipts[-1].read_text())
                log = receipts[-1].parent.parent / receipt['commands'][-1]['log']
                if ('CONDA_BACKUP_CXX: unbound variable' not in log.read_text(errors='replace')
                        or receipt['commands'][-1]['exit_code'] == 0):
                    raise ValueError('failed build is not the verified conda activation error')
                spec = json.loads(row['spec'])
                if git(spec['worktree'],'rev-parse','HEAD') != row['commit_sha']:
                    raise ValueError('source changed since failed build')
                audit = {'task': args.task, 'revision': row['revision'], 'commit': row['commit_sha'],
                         'failed_build': previous['id'], 'reason': args.reason, 'time': time.time()}
                save(state / 'tasks' / args.task / ('build-retry-' + str(time.time_ns()) + '.json'), audit)
                with db:
                    changed = db.execute("UPDATE tasks SET stage='build',status='queued',artifact=NULL,last_error=NULL,updated=? WHERE id=? AND status IN ('queued','blocked') AND stage IN ('triage','build')",
                                         (time.time(),args.task)).rowcount
                    if changed != 1:
                        raise ValueError('task changed during retry')
                db.close()
                print(json.dumps(audit));return 0
            finally:
                os.close(fd)
        if args.command == 'retry-build-inputs':
            fd = lock(state / 'scheduler.lock')
            if fd is None:
                raise ValueError('stop the scheduler before retrying a build')
            try:
                db = connect(state)
                row = db.execute('SELECT * FROM tasks WHERE id=?', (args.task,)).fetchone()
                if not row or row['status'] not in ('queued', 'blocked') or row['stage'] not in ('triage', 'build'):
                    raise ValueError('task is not waiting after a build failure')
                previous = db.execute("SELECT * FROM attempts WHERE task_id=? AND stage='build' ORDER BY started DESC LIMIT 1",
                                      (args.task,)).fetchone()
                if not previous or previous['state'] != 'failed' or previous['revision'] != row['revision']:
                    raise ValueError('no failed build for this exact revision')
                if git(json.loads(row['spec'])['worktree'], 'rev-parse', 'HEAD') != row['commit_sha']:
                    raise ValueError('source changed since failed build')
                receipts = sorted((state / 'tasks' / args.task / 'runs').glob('*-build.json'))
                matching = []
                for path in receipts:
                    receipt = json.loads(path.read_text())
                    if (previous['started'] <= receipt.get('created_at', 0) <= previous['finished']
                            and receipt.get('before', {}).get('commit') == row['commit_sha']):
                        matching.append((path, receipt))
                if len(matching) != 1:
                    raise ValueError('expected one build receipt for the latest failed attempt')
                receipt_path, receipt = matching[0]
                command = receipt['commands'][-1]
                log = (receipt_path.parent.parent / command['log']).resolve()
                if (command['exit_code'] == 0 or not log.is_relative_to(receipt_path.parent.parent.resolve())
                        or not log.is_file() or len(args.signature) < 12
                        or args.signature not in log.read_text(errors='replace')):
                    raise ValueError('exact failure signature is absent from the latest build log')
                old_hashes = command.get('input_hashes', {})
                changed_inputs = {path: {'old': old, 'new': config['input_hashes'].get(path)}
                                  for path, old in old_hashes.items()
                                  if config['input_hashes'].get(path) and config['input_hashes'][path] != old}
                if not changed_inputs:
                    raise ValueError('no pinned build input changed since the failed attempt')
                audit = {'task': args.task, 'revision': row['revision'], 'commit': row['commit_sha'],
                         'failed_build': previous['id'], 'receipt': str(receipt_path),
                         'signature': args.signature, 'changed_inputs': changed_inputs,
                         'reason': args.reason, 'time': time.time()}
                save(state / 'tasks' / args.task / ('build-input-retry-' + str(time.time_ns()) + '.json'), audit)
                with db:
                    changed = db.execute("UPDATE tasks SET stage='build',status='queued',artifact=NULL,last_error=NULL,updated=? WHERE id=? AND stage IN ('triage','build') AND status IN ('queued','blocked')",
                                         (time.time(), args.task)).rowcount
                    if changed != 1:
                        raise ValueError('task changed during build retry')
                db.close()
                print(json.dumps(audit));return 0
            finally:
                os.close(fd)
        if args.command == 'upgrade-source':
            fd = lock(state / 'scheduler.lock')
            if fd is None:
                raise ValueError('stop the scheduler before changing a source snapshot')
            try:
                db = connect(state)
                running = db.execute("SELECT count(*) FROM attempts WHERE state='running'").fetchone()[0]
                db.close()
                if running:
                    raise ValueError('wait for active workers before changing test sources')
                if args.name not in config.get('sources', {}):
                    raise ValueError('unknown source name')
                source = config['sources'][args.name]
                commit = git(source['repo'],'rev-parse',args.commit+'^{commit}')
                snapshot = source_snapshot(state,args.name,source['repo'],commit)
                old = {'commit':source['commit'], 'snapshot':config['source_snapshots'][args.name]}
                source['commit'] = commit
                config['source_snapshots'][args.name] = snapshot
                audit = {'source':args.name,'old':old,'new':{'commit':commit,'snapshot':snapshot},
                         'reason':args.reason,'time':time.time()}
                save(state/'upgrades'/(str(time.time_ns())+'-source.json'),audit)
                save(state/'config.json',config)
                print(json.dumps(audit));return 0
            finally:
                os.close(fd)
        if args.command == 'retry-test-inputs':
            fd = lock(state / 'scheduler.lock')
            if fd is None:
                raise ValueError('stop the scheduler before retrying a test')
            try:
                db = connect(state)
                row = db.execute('SELECT * FROM tasks WHERE id=?', (args.task,)).fetchone()
                if not row or row['stage'] != 'triage' or row['status'] != 'blocked' or not row['artifact']:
                    raise ValueError('task is not blocked in triage with a frozen artifact')
                latest = db.execute("SELECT * FROM attempts WHERE task_id=? ORDER BY started DESC LIMIT 1",
                                    (args.task,)).fetchone()
                error = json.loads(row['last_error'] or '{}')
                prefix = 'configured runner/environment input changed: '
                if (not latest or latest['stage'] != 'triage' or latest['state'] != 'failed' or
                        latest['revision'] != row['revision'] or not error.get('summary', '').startswith(prefix)):
                    raise ValueError('latest triage did not fail on a pinned input hash')
                path = error['summary'][len(prefix):]
                if path not in config['input_hashes'] or digest(path) != config['input_hashes'][path]:
                    raise ValueError('pinned input hash is still stale')
                previous = db.execute("SELECT * FROM attempts WHERE task_id=? AND stage='test' ORDER BY started DESC LIMIT 1",
                                      (args.task,)).fetchone()
                if not previous or previous['state'] != 'failed' or previous['revision'] != row['revision']:
                    raise ValueError('no failed test for the current revision')
                from opdev.artifact import verify
                verify(row['artifact'], dict(row))
                audit = {'task': args.task, 'revision': row['revision'], 'failed_test': previous['id'],
                         'input': path, 'input_sha256': config['input_hashes'][path],
                         'artifact': row['artifact'], 'reason': args.reason, 'time': time.time()}
                save(state / 'tasks' / args.task / ('test-retry-' + str(time.time_ns()) + '.json'), audit)
                with db:
                    changed = db.execute("UPDATE tasks SET stage='test',status='queued',last_error=NULL,updated=? WHERE id=? AND stage='triage' AND status='blocked'",
                                         (time.time(), args.task)).rowcount
                    if changed != 1:
                        raise ValueError('task changed during input retry')
                db.close()
                print(json.dumps(audit));return 0
            finally:
                os.close(fd)
        if args.command == 'retry-test-parity-update':
            fd = lock(state / 'scheduler.lock')
            if fd is None:
                raise ValueError('stop the scheduler before retrying a test')
            try:
                db = connect(state)
                row = db.execute('SELECT * FROM tasks WHERE id=?', (args.task,)).fetchone()
                if not row or row['status'] != 'blocked' or row['stage'] not in ('triage', 'test') or not row['artifact']:
                    raise ValueError('task is not blocked after a failed test with frozen artifact')
                previous = db.execute("SELECT * FROM attempts WHERE task_id=? AND stage='test' ORDER BY started DESC LIMIT 1",
                                      (args.task,)).fetchone()
                if not previous or previous['state'] != 'failed' or previous['revision'] != row['revision']:
                    raise ValueError('no failed test for this exact revision')
                request_path = state / 'attempts' / previous['id'] / 'request.json'
                if not request_path.is_file():
                    raise ValueError('missing frozen test request')
                old = json.loads(request_path.read_text())['config']['source_snapshots']
                current = config['source_snapshots']
                if set(old) != set(current) or any(old[name] != current[name] for name in old if name != 'parity'):
                    raise ValueError('a non-parity test source changed since the failed attempt')
                if old.get('parity') == current.get('parity'):
                    raise ValueError('parity source did not change since the failed attempt')
                error = json.loads(row['last_error'] or '{}')
                if not parity_retry_cause(error, failed_test_logs(state, args.task, previous['id'])):
                    raise ValueError('latest triage has no verified parity mechanism or old PTA-all-green gate failure')
                from opdev.artifact import verify
                verify(row['artifact'], dict(row))
                audit = {'task': args.task, 'revision': row['revision'], 'failed_test': previous['id'],
                         'old_parity': old['parity'], 'new_parity': current['parity'],
                         'artifact': row['artifact'], 'reason': args.reason, 'time': time.time()}
                save(state / 'tasks' / args.task / ('test-retry-' + str(time.time_ns()) + '.json'), audit)
                with db:
                    changed = db.execute("UPDATE tasks SET stage='test',status='queued',last_error=NULL,updated=? WHERE id=? AND stage IN ('triage','test') AND status='blocked'",
                                         (time.time(), args.task)).rowcount
                    if changed != 1:
                        raise ValueError('task changed during test retry')
                db.close()
                print(json.dumps(audit));return 0
            finally:
                os.close(fd)
        if args.command in ('retry-test-source', 'retry-test-runtime', 'retry-test-local-registry', 'retry-test-memory', 'retry-test-registry-schema'):
            fd = lock(state / 'scheduler.lock')
            if fd is None:
                raise ValueError('stop the scheduler before retrying a test')
            try:
                db = connect(state)
                row = db.execute('SELECT * FROM tasks WHERE id=?',(args.task,)).fetchone()
                if not row or row['status'] not in ('queued','blocked') or row['stage'] not in ('triage','test') or not row['artifact']:
                    raise ValueError('task is not waiting after a failed test with frozen artifact')
                previous = db.execute("SELECT * FROM attempts WHERE task_id=? AND stage='test' ORDER BY started DESC LIMIT 1",(args.task,)).fetchone()
                if not previous or previous['state'] != 'failed' or previous['revision'] != row['revision']:
                    raise ValueError('no failed test for this exact revision')
                expected = {
                    'retry-test-source': "ModuleNotFoundError: No module named 'tests.st.pta_parity'",
                    'retry-test-runtime': "ModuleNotFoundError: No module named 'torch_npu._C'",
                    'retry-test-local-registry': 'ValueError: Unregistered operators: ' + json.loads(row['spec'])['operator'],
                    'retry-test-memory': 'max_device_memory should be in range',
                    'retry-test-registry-schema': 'ValueError: Acceptance must be required, not_required or unspecified',
                }[args.command]
                if args.command == 'retry-test-local-registry':
                    local = state/'tasks'/args.task/'parity'
                    if not all((local/name).is_file() for name in ('tests/__init__.py', 'tests/st/__init__.py')):
                        raise ValueError('task-local registry package repair is missing')
                if args.command == 'retry-test-registry-schema':
                    operator = json.loads(row['spec'])['operator']
                    local = state/'tasks'/args.task/'parity-registry/operators'/(operator+'.yaml')
                    if not local.is_file() or 'backward: not_required' not in local.read_text():
                        raise ValueError('task-local registry acceptance repair is missing')
                logs = failed_test_logs(state, args.task, previous['id'])
                if not any(expected in p.read_text(errors='replace') for p in logs):
                    raise ValueError('latest failed test attempt does not contain the verified import error')
                from opdev.artifact import verify
                verify(row['artifact'],dict(row))
                audit = {'task':args.task,'revision':row['revision'],'failed_test':previous['id'],
                         'verified_error':expected,
                         'artifact':row['artifact'],'reason':args.reason,'time':time.time()}
                save(state/'tasks'/args.task/('test-retry-'+str(time.time_ns())+'.json'),audit)
                with db:
                    changed=db.execute("UPDATE tasks SET stage='test',status='queued',last_error=NULL,updated=? WHERE id=? AND status IN ('queued','blocked') AND stage IN ('triage','test')",
                                       (time.time(),args.task)).rowcount
                    if changed != 1:raise ValueError('task changed during test retry')
                db.close()
                print(json.dumps(audit));return 0
            finally:
                os.close(fd)
        if args.command == 'stop':
            identity = json.loads((state / 'scheduler.json').read_text())
            if alive(identity):
                os.kill(identity['pid'], signal.SIGTERM)
                print('Stopped dispatching; current workers keep their resources and may finish.')
            else:
                print('No live scheduler with the saved identity.')
            return 0
        if args.command == 'start':
            if any(os.environ.get(k, '') != v for k, v in config.get('host_environment', {}).items()):
                raise ValueError('host runtime environment differs from init; activate the recorded environment')
            if args.background:
                env = dict(os.environ);env['PYTHONPATH'] = str(Path(__file__).resolve().parents[1])
                command = [sys.executable, '-m', 'opdev', '--state', str(state), 'start']
                if args.until_idle:command.append('--until-idle')
                with (state / 'scheduler.log').open('ab') as log:
                    p = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL, start_new_session=True, env=env)
                print(json.dumps({'scheduler_pid': p.pid, 'log': str(state / 'scheduler.log')}));return 0
            from opdev.scheduler import Scheduler
            Scheduler(config).serve(args.until_idle);return 0
        db = connect(state)
        with db:
            if args.command == 'submit':
                specs = configuration.tasks(args.tasks, config)
                known = {x['id']: json.loads(x['spec']).get('depends_on', []) for x in rows(db, 'SELECT id,spec FROM tasks')}
                known.update({x['id']: x['depends_on'] for x in specs})
                def walk(name, ancestors):
                    if name not in known or name in ancestors:
                        raise ValueError('unknown/cyclic task dependency: ' + name)
                    for dep in known[name]:walk(dep, ancestors | {name})
                for name in known:walk(name, set())
                print(json.dumps({'submitted': sum(submit(db, spec) for spec in specs)}))
            elif args.command == 'status':
                tasks = rows(db, 'SELECT id,stage,status,revision,paused,repairs,last_error FROM tasks ORDER BY created')
                for task in tasks:
                    if task['status'] == 'queued':
                        spec = json.loads(db.execute('SELECT spec FROM tasks WHERE id=?', (task['id'],)).fetchone()[0])
                        waiting = [x for x in spec['depends_on'] if not db.execute("SELECT 1 FROM tasks WHERE id=? AND status='done'", (x,)).fetchone()]
                        task['waiting_for'] = 'dependencies: ' + ','.join(waiting) if waiting else 'resource/stage slot'
                        if config['stages'][task['stage']].get('requires_device', task['stage'] in ('admit', 'test')) and not eligible_devices(config,spec['chip']):
                            task['waiting_for'] = 'hardware: ' + spec['chip']
                    owned_cli.status_fields(config, db, task)
                print(json.dumps(tasks, ensure_ascii=False, indent=2))
            else:
                found = rows(db, 'SELECT * FROM tasks WHERE id=?', (args.task,))
                if not found:raise ValueError('unknown task')
                task = found[0]
                if args.command == 'inspect':
                    task['spec'] = json.loads(task['spec'])
                    task['attempts'] = rows(db, 'SELECT * FROM attempts WHERE task_id=? ORDER BY started', (args.task,))
                    owned_cli.status_fields(config, db, task)
                    print(json.dumps(task, ensure_ascii=False, indent=2))
                elif args.command == 'pause':
                    db.execute('UPDATE tasks SET paused=1 WHERE id=?', (args.task,))
                    print('Paused future stages; the current attempt may finish.')
                elif args.command == 'resume':
                    if db.execute("SELECT 1 FROM attempts WHERE task_id=? AND state='running'", (args.task,)).fetchone():
                        raise ValueError('task still has an active or quarantined worker; wait for a safe boundary')
                    if task['status']=='done':raise ValueError('completed task; use revise for a new revision')
                    admission = state / 'tasks' / args.task / 'admission-result.json'
                    if (json.loads(task['spec']).get('task_kind') != 'thirdparty'
                            and 'admit' in config['stages'] and task['stage'] not in ('analyze', 'admit')
                            and not admission.is_file()):
                        raise ValueError('legacy task lacks admission; use revise to restart at analyze')
                    db.execute("UPDATE tasks SET paused=0,status=CASE WHEN status='blocked' THEN 'queued' ELSE status END WHERE id=?", (args.task,))
                    print('Resumed; resource locks and revision checks still apply.')
                elif args.command == 'revise':
                    if db.execute("SELECT 1 FROM attempts WHERE task_id=? AND state='running'", (args.task,)).fetchone():
                        raise ValueError('task still has an active or quarantined worker; wait for a safe boundary')
                    if task['status']=='running':raise ValueError('pause and let the active attempt finish first')
                    admission = state / 'tasks' / args.task / 'admission-result.json'
                    third = json.loads(task['spec']).get('task_kind') == 'thirdparty'
                    restart_stage = ('analyze' if not (state/'tasks'/args.task/'thirdparty-plan.json').exists() else 'develop') if third else ('analyze' if 'admit' in config['stages'] and not admission.is_file() else 'develop')
                    retained_artifact = None
                    if task['artifact']:
                        if third:
                            from opdev.thirdparty_build import verify as verify_thirdparty
                            verify = lambda path, task: verify_thirdparty(path, task, json.loads(task['spec']))
                        else:
                            from opdev.artifact import verify
                        try:
                            verify(task['artifact'], task)
                            retained_artifact = task['artifact']
                        except (OSError, ValueError, KeyError):
                            pass
                    changed = db.execute("UPDATE tasks SET stage=?,status='queued',paused=0,artifact=?,repairs=0,last_error=? WHERE id=? AND status!='running'", (restart_stage, retained_artifact, args.reason, args.task)).rowcount
                    if not changed:raise ValueError('task started meanwhile; pause and wait for the active attempt')
                    save(state / 'tasks' / args.task / ('manual-revise-' + str(time.time_ns()) + '.json'),
                         {'reason': args.reason, 'previous_stage': task['stage'],
                          'previous_status': task['status'], 'previous_repairs': task['repairs'],
                          'retained_artifact': retained_artifact,
                          'restart_stage': restart_stage, 'time': time.time()})
                    print('Queued ' + restart_stage + '; prior evidence is retained.')
        db.close()
        return 0
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        print(type(exc).__name__ + ': ' + str(exc), file=sys.stderr)
        return 2

if __name__ == '__main__':
    raise SystemExit(main())
