"""Bounded-memory hashes, reused only within this process while stat identity holds."""
import hashlib
from pathlib import Path

_cache = {}

def digest(path):
    """Return the SHA256 of the exact file bytes."""
    path = Path(path).resolve()
    before = path.stat()
    key = (str(path), before.st_dev, before.st_ino, before.st_size,
           before.st_mtime_ns, before.st_ctime_ns)
    if key in _cache:
        return _cache[key]
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    after = path.stat()
    if key[1:] != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
        raise ValueError('evidence changed while hashing: ' + str(path))
    _cache[key] = value.hexdigest()
    return _cache[key]
