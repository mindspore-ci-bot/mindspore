"""Seed pristine FetchContent sources from a locally cached release archive."""
import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import uuid
import zipfile


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def archive_for(reference_deps, name):
    root = reference_deps / (name + '-subbuild') / (name + '-populate-prefix') / 'src'
    archives = [p for p in root.iterdir() if p.is_file() and
                (zipfile.is_zipfile(p) or tarfile.is_tarfile(p))]
    if len(archives) != 1:
        raise ValueError('expected one local release archive for ' + name)
    return archives[0]


def extract(archive, destination):
    destination.mkdir(parents=True)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as package:
            names = package.namelist()
            for name in names:
                path = Path(name)
                if path.is_absolute() or '..' in path.parts:
                    raise ValueError('unsafe archive path: ' + name)
            package.extractall(destination)
    else:
        with tarfile.open(archive) as package:
            package.extractall(destination, filter='data')
    children = list(destination.iterdir())
    return children[0] if len(children) == 1 and children[0].is_dir() else destination


def seed(reference_deps, target_deps, cache):
    reference_deps, target_deps, cache = map(Path, (reference_deps, target_deps, cache))
    cache.mkdir(parents=True, exist_ok=True)
    target_deps.mkdir(parents=True, exist_ok=True)
    lock = os.open(cache / '.lock', os.O_CREAT | os.O_RDWR, 0o600)
    try:
        for source in sorted(reference_deps.glob('*-src')):
            name = source.name[:-4]
            archive = archive_for(reference_deps, name)
            target = target_deps / source.name
            identifier = name + '-' + digest(archive)[:20]
            pristine = cache / identifier
            if not pristine.is_dir():
                fcntl.flock(lock, fcntl.LOCK_EX)
                try:
                    if not pristine.is_dir():
                        scratch = cache / (identifier + '.tmp-' + uuid.uuid4().hex)
                        root = extract(archive, scratch)
                        root.rename(pristine)
                        if scratch.exists():
                            shutil.rmtree(scratch)
                finally:
                    fcntl.flock(lock, fcntl.LOCK_UN)
            target.mkdir(parents=True, exist_ok=True)
            subprocess.run(['rsync', '-a', '--delete', '--exclude=/_build/',
                            str(pristine) + '/', str(target) + '/'], check=True)
        return len(list(reference_deps.glob('*-src')))
    finally:
        os.close(lock)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference_deps')
    parser.add_argument('target_deps')
    parser.add_argument('cache')
    args = parser.parse_args()
    count = seed(args.reference_deps, args.target_deps, args.cache)
    print('Prepared ' + str(count) + ' pristine local dependency sources')


if __name__ == '__main__':
    main()
