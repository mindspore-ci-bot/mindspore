import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import uuid


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def git(repo, *args):
    return subprocess.check_output(['git', '-C', str(repo), *args], stderr=subprocess.PIPE, text=True).strip()


def clean(repo):
    if git(repo, 'status', '--porcelain', '--untracked-files=no'):
        raise ValueError('tracked changes in ' + str(repo))


def lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    return fd


def resource_path(root, name):
    return Path(root) / (hashlib.sha256(name.encode()).hexdigest() + '.lock')


def proc_identity(pid):
    try:
        text = Path('/proc/' + str(pid) + '/stat').read_text()
        fields = text[text.rindex(')') + 2:].split()
        if fields[0] == 'Z':
            return None
        return fields[19]  # starttime, field 22
    except (OSError, ValueError, IndexError):
        return None


def boot_id():
    return Path('/proc/sys/kernel/random/boot_id').read_text().strip()


def alive(row):
    return bool(row.get('proc_start') and row.get('boot_id') == boot_id() and row.get('pid')
                and proc_identity(row['pid']) == row['proc_start'])


def group_alive(pgid):
    # A vanished group needs no global /proc scan on a busy build host.
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # Existing groups can contain only zombies; retain the member-state check.
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():
            continue
        try:
            text = (entry / 'stat').read_text()
            fields = text[text.rindex(')') + 2:].split()
            if fields[0] != 'Z' and int(fields[2]) == pgid:
                return True
        except (OSError, ValueError, IndexError):
            pass
    return False


def format_argv(argv, values):
    # Substitute only named placeholders. Python code/JSON braces are untouched.
    result = []
    for arg in argv:
        for key, value in values.items():
            arg = arg.replace('{' + key + '}', str(value))
        result.append(arg)
    return result
