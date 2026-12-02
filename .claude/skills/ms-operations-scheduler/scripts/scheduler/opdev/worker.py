"""N task-lifetime workers. Only verified delivery releases task ownership."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from . import agent
from .core import (boot, claim, config, database, digest, environment, git, group_alive, lock,
                   process, read, save, update)


def prepare(state, row):
    spec = json.loads(row['spec'])
    directory = Path(state) / 'tasks' / row['id']
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'records').mkdir(exist_ok=True)
    worktree = Path(row['worktree'])
    branch = 'opdev/' + digest(str(Path(state).resolve()))[:10] + '/' + row['id']
    owner_path = worktree.parent / 'checkout.json'
    if not worktree.exists():
        worktree.parent.mkdir(parents=True, exist_ok=True)
        git(spec['repo'], 'worktree', 'add', '-b', branch, str(worktree), spec['start'])
    elif not (directory / 'assignment.json').exists():
        current_branch = git(worktree, 'symbolic-ref', '--short', 'HEAD')
        if current_branch != branch:
            owner = read(owner_path) if owner_path.exists() else {}
            with database(state) as db:
                old = db.execute('SELECT status FROM tasks WHERE id=?', (owner.get('task'),)).fetchone()
            if not old or old['status'] != 'done':
                raise ValueError('slot checkout is still owned by an unfinished or unknown task')
            if git(worktree, 'status', '--porcelain', '--untracked-files=no'):
                raise ValueError('completed checkout has new tracked changes; refusing to overwrite')
            git(worktree, 'switch', '-c', branch, spec['start'])
    if git(worktree, 'rev-parse', '--show-toplevel') != str(worktree):
        raise ValueError('assigned worktree path is not its checkout root')
    actual = Path(git(worktree, 'rev-parse', '--git-common-dir'))
    original = Path(git(spec['repo'], 'rev-parse', '--git-common-dir'))
    if (worktree / actual).resolve() != (Path(spec['repo']) / original).resolve():
        raise ValueError('worktree belongs to a different repository')
    binding = directory / 'assignment.json'
    expected = {'worktree': str(worktree), 'spec': spec}
    if binding.exists() and read(binding) != expected:
        raise ValueError('existing worktree assignment differs from task')
    save(binding, expected)
    save(owner_path, {'task': row['id'], 'branch': branch})
    return directory


def cleanup(row, directory):
    """Clean a delivered task, keeping the fixed checkout and build/ccache caches."""
    worktree = Path(row['worktree'])
    scratch = worktree.parent / 'tmp' / row['id']
    if git(worktree, 'status', '--porcelain', '--untracked-files=no'):
        raise ValueError('cleanup refused: tracked source changed after delivery')
    # Records are always outside the checkout and scratch directories. Fail
    # closed if a misconfigured location would erase acceptance evidence.
    if directory.is_relative_to(worktree) or directory.is_relative_to(scratch):
        raise ValueError('task evidence overlaps a cleanup directory')
    def size(root):
        total = 0
        for parent, dirs, files in os.walk(root, followlinks=False):
            dirs[:] = [d for d in dirs if d != '.git']
            for name in files:
                p = Path(parent) / name
                if not p.is_symlink():
                    total += p.stat().st_blocks * 512
        return total
    before = size(worktree) + size(scratch)
    if scratch.exists():
        # Unregister temporary test worktrees before removing the task scratch.
        for parent, dirs, files in os.walk(scratch, topdown=False, followlinks=False):
            if '.git' in files:
                git(parent, 'worktree', 'remove', '--force', parent)
        shutil.rmtree(scratch)
    # This checkout was created exclusively for this pool. All raw reports and
    # review evidence must already be in records; ignored outputs/venvs/wheels
    # are expendable after the final delivery gate. Keep incremental builds.
    removed = git(worktree, 'clean', '-ffdx', '-e', '/build/')
    cores = []
    build = worktree / 'build'
    if not build.is_symlink():
        for parent, _, files in os.walk(build, followlinks=False):
            for name in files:
                if re.fullmatch(r'core(?:\.[0-9]+)?', name):
                    p = Path(parent) / name
                    cores.append(str(p))
                    p.unlink()
    save(directory / 'cleanup.json', {'completed_at': time.time(), 'removed': removed.splitlines(),
          'scratch': str(scratch), 'core_dumps': cores,
          'released_bytes': max(0, before - size(worktree)),
          'preserved': [str(directory), str(build), str(worktree.parent / 'cache')]})


def require_idle_task(row, directory):
    """A tool may call setsid(); its task identity survives the process group."""
    expected = {b'OPDEV_POOL_TASK=' + row['id'].encode(),
                b'OPDEV_POOL_RECORDS=' + str(directory / 'records').encode()}
    active = []
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            if expected.issubset(set((proc / 'environ').read_bytes().split(b'\0'))):
                active.append(proc.name)
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    if active:
        raise ValueError('Task tools still running; delivery/cleanup held for PIDs: ' + ','.join(active))


def finish(state, row, directory):
    require_idle_task(row, directory)
    delivery = json.loads(row['delivery'])
    if git(row['worktree'], 'rev-parse', 'HEAD') != delivery['commit']:
        raise ValueError('source changed after verified delivery; cleanup is held')
    cleanup(row, directory)
    update(state, row['id'], status='done', slot=None, pending=None,
           pr_url=delivery['pr_url'], message='PR verified; temporary files cleaned; build slot reusable.')


def fingerprint(row, directory):
    """Detect actual changed source/evidence, not chat text or growing CLI logs."""
    value = git(row['worktree'], 'rev-parse', 'HEAD') + git(row['worktree'], 'diff', 'HEAD', '--binary')
    for name in git(row['worktree'], 'ls-files', '--others', '--exclude-standard').splitlines():
        path = Path(row['worktree']) / name
        if path.is_file():
            value += str((name, path.stat().st_size, path.stat().st_mtime_ns))
    for path in sorted((directory / 'records').rglob('*')):
        if path.is_file() and path.suffix not in ('.log', '.jsonl') and not path.name.startswith(('check-', 'remote-')):
            value += str((str(path.relative_to(directory)), path.stat().st_size, path.stat().st_mtime_ns))
    return digest(value)


def verify(cfg, row, directory, result, turn, lock_fds):
    """Use the operator skill's existing delivery gate; do not reimplement it."""
    require_idle_task(row, directory)
    record_path = Path(result.get('task_record', '')).resolve()
    if not record_path.is_relative_to(directory / 'records'):
        raise ValueError('task_record must be inside this task records directory')
    record = read(record_path)
    if not isinstance(record, dict):
        raise ValueError('delivery record must be a JSON object')
    spec = json.loads(row['spec'])
    for field, expected in (('operator', spec['operator']), ('repo', row['worktree']),
                            ('base_commit', spec['base']), ('target_repo', spec['target_repo']),
                            ('target_branch', spec['target_branch'])):
        if field == 'operator' and 'source_operator' in record:
            source = record['source_operator']
            target = record.get('operator')
            if not isinstance(source, str) or source != expected:
                raise ValueError('delivery record differs from assigned task: source_operator')
            if not isinstance(target, str) or not target.strip():
                raise ValueError('delivery record needs a nonempty target operator')
            continue
        accepted = {expected}
        if field == 'operator' and expected.startswith('torch.'):
            # Native task records may omit only the upstream namespace. Keep
            # the complete function/method path to avoid matching another API.
            suffix = expected.removeprefix('torch.')
            accepted.add(suffix)
            if not suffix.startswith('Tensor.'):
                accepted.add('mint.' + suffix)
        if record.get(field) not in accepted:
            raise ValueError('delivery record differs from assigned task: ' + field)
    head = git(row['worktree'], 'rev-parse', 'HEAD')
    if 'verify_command' in cfg:
        replacements = {'{task_record}': str(record_path), '{worktree}': row['worktree'],
                        '{operator_skill}': cfg['operator_skill'], '{python}': cfg['python']}
        cmd = [replacements.get(arg, arg) for arg in cfg['verify_command']]
    else:
        tests = record.get('tests', {})
        if not isinstance(tests, dict):
            raise ValueError('tests must contain the original acceptance report references')
        for test in tests.values():
            report = test.get('result_report') if isinstance(test, dict) else None
            if isinstance(report, dict) and report.get('path'):
                path = (record_path.parent / report['path']).resolve()
                if not path.is_relative_to(directory / 'records'):
                    raise ValueError('copy raw acceptance reports into task records before delivery cleanup')
        contract = record.get('workflow_contract')
        if not isinstance(contract, dict) or contract.get('delivery_gate') != 1:
            raise ValueError('native delivery must enable independent review and generated-body checks')
        cmd = [cfg['python'], str(Path(cfg['operator_skill']) / 'scripts/operator_task.py'),
               'check', '--task', str(record_path), '--stage', 'delivered']
    with (turn / 'verify.log').open('wb') as output:
        child = subprocess.Popen(cmd, cwd=row['worktree'], env=environment(cfg),
                                 stdout=output, stderr=subprocess.STDOUT, pass_fds=tuple(lock_fds))
        try:
            code = child.wait(timeout=cfg['verify_timeout'])
        except subprocess.TimeoutExpired:
            child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            raise ValueError('delivery verifier timed out; inspect ' + str(turn / 'verify.log')) from None
    if code:
        raise ValueError('delivery verification failed; inspect ' + str(turn / 'verify.log'))
    if git(row['worktree'], 'rev-parse', 'HEAD') != head:
        raise ValueError('HEAD changed during delivery verification')
    if 'verify_command' not in cfg:
        report = read(record_path.parent / 'check-delivered.json')
        if not isinstance(report, dict) or report.get('automated_checks_passed') is not True:
            raise ValueError('delivery check has no successful report')
    delivery = record.get('delivery')
    if not isinstance(delivery, dict):
        raise ValueError('delivery record lacks a PR identity')
    number = str(delivery.get('pr', ''))
    if not number.isdigit():
        raise ValueError('delivery record lacks a real PR number')
    url = 'https://gitcode.com/' + spec['target_repo'] + '/pull/' + number
    if spec.get('existing_pr') and spec['existing_pr'].rstrip('/') != url:
        raise ValueError('delivery created/updated a different PR than assigned')
    save(directory / 'delivery.json', {'pr_url': url, 'commit': head, 'verified_at': time.time(),
                                      'task_record': str(record_path), 'log': str(turn / 'verify.log')})
    return url


def consume(state, cfg, row, directory, turn, lock_fds):
    row['kind'] = cfg['agent']['kind']
    agent.recover_session(state, row, turn)
    if not row.get('session'):
        result = {'status': 'continue', 'summary': 'CLI did not establish a session; inspect ' + str(turn / 'agent.jsonl')}
    else:
        try:
            result = read(turn / 'result.json')
            if not isinstance(result, dict) or result.get('status') not in ('continue', 'wait', 'blocked', 'done'):
                raise ValueError('invalid result status')
        except (ValueError, OSError):
            result = {'status': 'continue', 'summary': 'Previous turn did not leave a valid result; read its log and continue.'}
    # Provider errors are external waits, not failed implementation repairs.
    exit_path = turn / 'exit.json'
    if result['status'] == 'continue' and exit_path.exists() and read(exit_path).get('code'):
        log = turn / 'agent.jsonl'
        provider_error = ''
        if log.exists():
            with log.open(errors='replace') as stream:
                for line in stream:
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    if event.get('type') in ('error', 'turn.failed'):
                        message = str(event.get('message') or event.get('error', {}).get('message', ''))
                        if any(marker in message.lower() for marker in
                               ('usage limit', 'rate limit', 'insufficient_quota')):
                            provider_error = message[:1000]
        if provider_error:
            result = {'status': 'wait', 'summary': 'Provider capacity wait: ' + provider_error,
                      'retry_after': 600}
    message = str(result.get('summary', ''))[:4000]
    if result['status'] == 'done':
        try:
            url = verify(cfg, row, directory, result, turn, lock_fds)
        except (ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError) as exc:
            message = str(exc)
        else:
            delivery = json.dumps({'pr_url': url, 'commit': git(row['worktree'], 'rev-parse', 'HEAD')})
            update(state, row['id'], delivery=delivery, pr_url=url)
            row['delivery'] = delivery
            finish(state, row, directory)
            return
    if result['status'] == 'blocked':
        evidence = result.get('evidence')
        valid = isinstance(evidence, list) and evidence and all(
            isinstance(p, str) and Path(p).is_file() for p in evidence)
        if result.get('reason') in ('credentials', 'user_decision', 'core_mechanism') and valid and message.strip():
            # Keep the slot assigned. An external obstacle is not delivery.
            update(state, row['id'], status='blocked', pending=None, message=message)
            return
        message += '\nOrdinary failures remain yours to diagnose and repair; only evidenced external blockers stop a task.'
    current = fingerprint(row, directory)
    stalled = row['stalled'] + 1 if current == row['fingerprint'] else 0
    delay = cfg['retry_seconds']
    if result['status'] == 'wait':
        delay = max(delay, min(3600, max(0, int(result.get('retry_after', 0)))))
        # Real resource waits are resumed automatically and do not spend a repair budget.
        stalled = row['stalled']
    else:
        delay = min(120, delay * 2 ** min(stalled, 4))
    blocked = stalled >= cfg['max_no_progress_turns']
    if blocked:
        message = 'Repeated turns produced no source/evidence progress. Last result: ' + message
    update(state, row['id'], status='blocked' if blocked else 'running', pending=None,
           fingerprint=current, stalled=stalled, next_run=time.time() + delay, message=message)


def paths(state, cfg, slot):
    return Path(state) / 'workers' / str(slot), Path(cfg['workspace']) / 'slots' / str(slot)


def worker(state, slot):
    state = Path(state).resolve()
    cfg = config(state)
    info, slot_dir = paths(state, cfg, slot)
    info.mkdir(parents=True, exist_ok=True)
    fd = lock(slot_dir / '.worker.lock')
    if fd is None:
        return 0
    # Recheck after obtaining the lock; orphaned tool descendants may not retain
    # inherited descriptors, but still retain the dedicated process group.
    previous = read(info / 'process.json') if (info / 'process.json').exists() else None
    if group_alive(previous):
        os.close(fd)
        return 0
    identity = {**process(os.getpid()), 'boot': boot(), 'state_dir': str(state)}
    if identity['pgid'] != os.getpid():
        os.close(fd)
        raise ValueError('worker must run in its own process group')
    save(info / 'process.json', identity)
    try:
        while True:
            save(info / 'heartbeat.json', {'time': time.time(), 'pid': os.getpid()})
            # A CLI may finish while its tool is still compiling. Never release
            # the slot or start another model turn until that process exits.
            if group_alive(identity, exclude=os.getpid()):
                time.sleep(cfg['poll_seconds'])
                continue
            # Pick up updated user authorization/model policy between turns.
            cfg = config(state)
            row = claim(state, cfg, slot)
            if row is None or row['next_run'] > time.time():
                time.sleep(cfg['poll_seconds'])
                continue
            try:
                directory = prepare(state, row)
                if row['delivery']:
                    finish(state, row, directory)
                    continue
                if row['pending']:
                    turn = Path(row['pending'])
                    consume(state, cfg, row, directory, turn, [fd])
                    continue
                turn = directory / 'turns' / str(row['turns'] + 1)
                turn.mkdir(parents=True, exist_ok=True)
                before = fingerprint(row, directory)
                update(state, row['id'], turns=row['turns'] + 1, pending=str(turn), fingerprint=before)
                row.update(turns=row['turns'] + 1, pending=str(turn), fingerprint=before)
                agent.run(state, cfg, row, turn, None, [fd])
                # Consumption happens on the next loop, after surviving children
                # exit and with the freshly persisted session ID.
            except (ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError) as exc:
                failures = row['stalled'] + 1
                update(state, row['id'], status='blocked' if failures >= cfg['max_no_progress_turns'] else 'running',
                       stalled=failures, message=str(exc)[:4000], pending=None,
                       next_run=time.time() + min(120, cfg['retry_seconds'] * 2 ** min(failures, 4)))
            time.sleep(cfg['poll_seconds'])
    finally:
        os.close(fd)
