#!/usr/bin/python3
"""Offline CLI fixture. Never contacts a provider or publishes anything."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

args = sys.argv[1:]
if args[0] == 'export':
    print(json.dumps({'info': {'id': args[1]}}))
    raise SystemExit(0)
root = Path(os.environ['FIXTURE_ROOT'])
task = os.environ['OPDEV_POOL_TASK']
behavior = json.loads((root / 'behaviors.json').read_text(encoding='utf-8')).get(task, {})
records = Path(os.environ['OPDEV_POOL_RECORDS'])
callfile = root / (task + '.calls')
count = int(callfile.read_text(encoding='utf-8')) + 1 if callfile.exists() else 1
callfile.write_text(str(count), encoding='utf-8')
session = 'session-' + task
resuming = session in args
with (root / 'calls.jsonl').open('a', encoding='utf-8') as out:
    fcntl.flock(out, fcntl.LOCK_EX)
    out.write(json.dumps({'task': task, 'turn': count, 'resume': resuming, 'argv': args[:-1],
                          'time': time.time(), 'pid': os.getpid()}) + '\n')
if 'exec' in args:
    print(json.dumps({'type': 'thread.started', 'thread_id': session}), flush=True)
    result_path = Path(args[args.index('-o') + 1])
    context = sys.stdin.read()
else:
    print(json.dumps({'type': 'step_start', 'sessionID': session}), flush=True)
    context = args[-1]
    result_path = records.parent / 'turns' / str(count) / 'result.json'
mode = behavior.get('mode', 'normal')
if mode == 'cleanup':
    build = Path.cwd() / 'build'
    build.mkdir(exist_ok=True)
    cache = build / 'cache-object.o'
    if not cache.exists():
        cache.write_bytes(b'valid incremental build cache')
    (build / 'core.54321').write_bytes(b'core dump')
    output = Path.cwd() / 'output'
    output.mkdir(exist_ok=True)
    (output / 'redundant.whl').write_bytes(b'temporary wheel')
    (Path(os.environ['TMPDIR']) / 'temporary-unpacked-file').write_text('temporary', encoding='utf-8')
    (root / (task + '.cache-inode')).write_text(str(cache.stat().st_ino), encoding='utf-8')
if behavior.get('hold') and count == 1:
    (root / (task + '.started')).write_text(str(os.getpid()), encoding='utf-8')
    while not (root / (task + '.release')).exists():
        time.sleep(.02)
if mode == 'orphan' and count == 1:
    # The orphan fixture must outlive this CLI process to exercise slot ownership.
    # pylint: disable-next=consider-using-with
    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(1.2)'],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True)
    (root / (task + '.orphan')).write_text(str(child.pid), encoding='utf-8')
if mode == 'invalid':
    result_path.write_text('bad json', encoding='utf-8')
    raise SystemExit(0)
if mode == 'crash' and count == 1:
    raise SystemExit(2)
state = 'continue' if count <= behavior.get('continue_turns', 1) else 'done'
if mode == 'stall':
    state = 'continue'
else:
    (records / 'implementation.txt').write_text('real evidence version ' + str(count), encoding='utf-8')
record = {'operator': 'torch.' + task, 'repo': os.getcwd(),
          'base_commit': os.environ['FIXTURE_BASE'], 'target_repo': 'mindspore/mindspore',
          'target_branch': 'next_gen', 'workflow_contract': {'delivery_gate': 1},
          'delivery': {'pr': 12345}, 'ready': not (mode == 'gate' and count < 3)}
if state == 'done':
    (records / 'task.json').write_text(json.dumps(record), encoding='utf-8')
result = {'status': state, 'summary': 'fixture turn ' + str(count), 'task_record': str(records / 'task.json'),
          'reason': 'none', 'evidence': [], 'retry_after': 0}
if mode == 'external':
    result.update(status='blocked', reason='credentials', evidence=[str(records / 'implementation.txt')])
if mode == 'wait' and count == 1:
    result.update(status='wait', retry_after=0)
result_path.write_text(json.dumps(result), encoding='utf-8')
print(json.dumps({'type': 'turn.completed'}), flush=True)
