"""Small task-pool CLI. The supervisor never makes operator development decisions."""
import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from . import core
from .worker import paths, worker


def supervisor(state):
    """Monitor worker ownership and start only unoccupied slots."""
    cfg = core.config(state)
    fd = core.lock(Path(state) / 'supervisor.lock')
    if fd is None:
        raise ValueError('this queue already has a supervisor')
    stopping = False
    children = []

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        while not stopping:
            for slot in range(cfg['slots']):
                info, slot_dir = paths(state, cfg, slot)
                identity = core.read(info / 'process.json') if (info / 'process.json').exists() else None
                if core.group_alive(identity):
                    continue
                probe = core.lock(slot_dir / '.worker.lock')
                if probe is None:
                    continue
                os.close(probe)
                info.mkdir(parents=True, exist_ok=True)
                with (info / 'worker.log').open('ab') as log:
                    # Workers intentionally outlive the supervisor; a context manager would wait here.
                    # pylint: disable-next=consider-using-with
                    child = subprocess.Popen([sys.executable, '-m', 'opdev', '_worker', '--state', str(state),
                                              '--slot', str(slot)], stdin=subprocess.DEVNULL,
                                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    children.append(child)
            children = [p for p in children if p.poll() is None]
            time.sleep(cfg['poll_seconds'])
    finally:
        # Workers own their jobs and keep running. Restarting this monitor is safe.
        os.close(fd)
    return 0


def device_idle(cfg, number):
    """Wait for foreign jobs too; an unknown/incomplete probe is never free."""
    if not cfg.get('devices_idle_only', True):
        return True
    try:
        result = subprocess.run(['npu-smi', 'info'], env=core.environment(cfg),
                                capture_output=True, text=True, timeout=15, check=False)
    except (OSError, subprocess.SubprocessError):
        return False
    if result.returncode or 'Process id' not in result.stdout:
        return False
    idle = re.findall(r'No running processes found in NPU (\d+)\s', result.stdout)
    return str(number) in idle


def device(state, argv):
    """Run one device command while holding an allocated device lock."""
    cfg = core.config(state)
    if argv and argv[0] == '--':
        argv = argv[1:]
    if not argv:
        raise ValueError('device requires a command after --')
    if not cfg['devices']:
        raise ValueError('no devices allocated in this machine configuration')
    directory = Path(cfg.get('device_lock_dir', '~/.cache/opdev-device-locks')).expanduser()
    last_notice = 0
    # One shared lock namespace per host/user, independent of queue or slot.
    while True:
        # A host may allocate newly idle cards while this command is queued.
        # Reload before acquiring; an already running command keeps its lock.
        cfg = core.config(state)
        for number in cfg['devices']:
            fd = core.lock(directory / (number + '.lock'))
            if fd is None:
                continue
            try:
                if not device_idle(cfg, number):
                    continue
                env = core.environment(cfg)
                env.update(ASCEND_RT_VISIBLE_DEVICES=number, OPDEV_POOL_DEVICE=number)
                return subprocess.call(argv, env=env, pass_fds=(fd,))
            finally:
                os.close(fd)
        if time.monotonic() - last_notice > 60:
            print('Waiting for an idle allocated NPU: ' + ','.join(cfg['devices']), file=sys.stderr, flush=True)
            last_notice = time.monotonic()
        time.sleep(cfg['poll_seconds'])


def status(state):
    """Report pool tasks, process liveness and quiet-task attention."""
    cfg = core.config(state)
    rows = core.tasks(state)
    for row in rows:
        row.pop('spec')
        row['attention'] = None
        if row['status'] == 'running' and row['slot'] is not None:
            info, _ = paths(state, cfg, row['slot'])
            identity = core.read(info / 'process.json') if (info / 'process.json').exists() else None
            row['process_group_alive'] = core.group_alive(identity)
            activity = row['updated']
            if row['pending']:
                log = Path(row['pending']) / 'agent.jsonl'
                if log.exists():
                    activity = max(activity, log.stat().st_mtime)
            if time.time() - activity > cfg['attention_seconds']:
                row['attention'] = 'No recent log/progress; inspect the active CLI/build. Slot remains reserved.'
    return {'paused': core.paused(state), 'slots': cfg['slots'], 'tasks': rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for action in ('init', 'submit', 'run', 'status', 'pause', 'unpause', 'resume', 'device', '_worker'):
        cmd = sub.add_parser(action)
        cmd.add_argument('--state', required=True, type=lambda s: Path(s).expanduser().resolve())
        if action == 'init':
            cmd.add_argument('config')
        if action == 'submit':
            cmd.add_argument('tasks')
        if action == 'resume':
            cmd.add_argument('task')
        if action == '_worker':
            cmd.add_argument('--slot', required=True, type=int)
        if action == 'device':
            cmd.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    try:
        if args.action == 'init':
            core.initialize(args.config, args.state)
            result = {'state': str(args.state), 'initialized': True}
        else:
            core.config(args.state)  # Refuse an old/incomplete state even for status.
            if args.action == 'submit':
                result = {'submitted': core.submit(args.state, args.tasks)}
            elif args.action == 'status':
                result = status(args.state)
            elif args.action in ('pause', 'unpause'):
                core.set_pause(args.state, args.action == 'pause')
                result = {'paused': args.action == 'pause'}
            elif args.action == 'resume':
                core.resume(args.state, args.task)
                result = {'resumed': args.task}
            elif args.action == 'run':
                return supervisor(args.state)
            elif args.action == 'device':
                return device(args.state, args.command)
            else:
                cfg = core.config(args.state)
                if not 0 <= args.slot < cfg['slots']:
                    raise ValueError('slot is outside configured range')
                return worker(args.state, args.slot)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
