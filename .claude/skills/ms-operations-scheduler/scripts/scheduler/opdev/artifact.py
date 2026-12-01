"""Freeze a complete package. Never hardlink to the mutable build directory."""
import json
import os
from pathlib import Path
import shutil
import stat
import tarfile
import subprocess
import uuid
import zipfile

from opdev.util import digest, git, save


def readonly(root):
    for path in root.rglob('*'):
        if not path.is_symlink():
            path.chmod(path.stat().st_mode & ~0o222)
    root.chmod(root.stat().st_mode & ~0o222)


def inventory(root):
    entries = {}
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise ValueError('runtime snapshot must not contain symlinks: ' + str(path))
        if path.is_file():
            entries[str(path.relative_to(root))] = {'sha256': digest(path), 'size': path.stat().st_size}
    if not entries:
        raise ValueError('empty runtime artifact')
    return entries


def freeze(config, task, attempt, source_repo=None, artifact_source=None,
           source_worktree=None, build_slot=None, build_identity=None):
    state = Path(config['state'])
    final = state / 'artifacts' / attempt
    temp = final.with_name(final.name + '.tmp')
    temp.mkdir(parents=True)
    runtime = temp / 'runtime'
    source_repo = Path(source_repo or config['build_repo'])
    source = Path(artifact_source or config['artifact']['source'])
    source_worktree = Path(source_worktree) if source_worktree else None
    def build_evidence_path(path):
        path = Path(path)
        if source_worktree and path.is_relative_to(source_worktree):
            return source_repo / path.relative_to(source_worktree)
        if config.get('build_mode') in ('worktree', 'slots') and path.is_relative_to(config['build_repo']):
            return source_repo / path.relative_to(config['build_repo'])
        return path
    try:
        if config['artifact']['kind'] == 'directory':
            shutil.copytree(source, runtime, symlinks=True)
        else:
            runtime.mkdir()
            # All wheel files remain inside runtime; Python package and shared libs travel together.
            with zipfile.ZipFile(source) as wheel:
                for item in wheel.infolist():
                    dest = (runtime / item.filename).resolve()
                    if not dest.is_relative_to(runtime.resolve()) or stat.S_ISLNK(item.external_attr >> 16):
                        raise ValueError('unsafe wheel entry: ' + item.filename)
                    wheel.extract(item, runtime)
                if not list(runtime.glob('*.dist-info/WHEEL')):
                    raise ValueError('not a wheel package')
                if list(runtime.glob('*.data')):
                    raise ValueError('wheel .data relocation needs an explicit installer profile')
        manifest = {'version': 1, 'task': task['id'], 'revision': task['revision'],
                    'commit': task['commit_sha'], 'tree': git(source_repo, 'rev-parse', 'HEAD^{tree}'),
                    'files': inventory(runtime), 'artifact_source': str(source),
                    'config_sha256': digest(state / 'config.json'),
                    'build_slot': str(build_slot) if build_slot else None}
        if build_identity is not None:
            manifest['build_identity'] = build_identity
        manifest['build_evidence'] = {}
        # Capture generated inputs while the build lock is still held. Later builds may overwrite them.
        for index, source_path in enumerate(config.get('build_evidence', [])):
            path = build_evidence_path(source_path)
            target = temp / 'build-evidence' / (str(index) + '-' + path.name)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            manifest['build_evidence'][str(path)] = {'path': str(target.relative_to(temp)), 'sha256': digest(target)}
        plan = state / 'tasks' / task['id'] / 'build-evidence.json'
        if plan.exists():
            for index, source_path in enumerate(json.loads(plan.read_text())['files']):
                path = build_evidence_path(source_path)
                if not path.resolve().is_relative_to(source_repo.resolve()):
                    raise ValueError('build evidence must come from this task build checkout')
                target = temp / 'build-evidence' / ('task-' + str(index) + '-' + path.name)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
                manifest['build_evidence'][str(path)] = {'path': str(target.relative_to(temp)), 'sha256': digest(target)}
        save(temp / 'manifest.json', manifest)
        readonly(temp)
        temp.rename(final)
        return str(final)
    except Exception:
        # Leave incomplete snapshots for diagnosis; they are never made eligible for tests.
        raise


def verify(path, task):
    root = Path(path)
    data = json.loads((root / 'manifest.json').read_text())
    if data['task'] != task['id'] or data['revision'] != task['revision'] or data['commit'] != task['commit_sha']:
        raise ValueError('artifact belongs to another task/revision')
    # Full hash verification before first use. This is once per test attempt, not each test method.
    if inventory(root / 'runtime') != data['files']:
        raise ValueError('artifact changed after publication')
    for entry in data.get('build_evidence', {}).values():
        evidence = (root / entry['path']).resolve()
        if not evidence.is_relative_to(root.resolve()) or digest(evidence) != entry['sha256']:
            raise ValueError('captured build evidence changed after publication')
    return data


def reuse_verified(config, old_path, old_task, new_task, attempt, source_repo):
    """Copy an immutable runtime after the skill confirms only non-build inputs changed."""
    old = verify(old_path, old_task)
    final = Path(config['state']) / 'artifacts' / attempt
    temp = final.with_name(final.name + '.tmp')
    temp.mkdir(parents=True)
    shutil.copytree(Path(old_path) / 'runtime', temp / 'runtime')
    if (Path(old_path) / 'build-evidence').is_dir():
        shutil.copytree(Path(old_path) / 'build-evidence', temp / 'build-evidence')
    manifest = dict(old)
    manifest.update(task=new_task['id'], revision=new_task['revision'],
                    commit=new_task['commit_sha'], tree=git(source_repo, 'rev-parse', 'HEAD^{tree}'),
                    reused_from=str(old_path), config_sha256=digest(Path(config['state']) / 'config.json'))
    save(temp / 'manifest.json', manifest)
    readonly(temp)
    temp.rename(final)
    return str(final)


def source_snapshot(state, name, repo, commit):
    commit = git(repo, 'rev-parse', commit + '^{commit}')
    final = Path(state) / 'sources' / name / commit
    if final.exists():
        return str(final)
    temp = final.with_name(commit + '.' + uuid.uuid4().hex)
    temp.mkdir(parents=True)
    archive = temp / 'source.tar'
    with archive.open('wb') as stream:
        subprocess.run(['git', '-C', repo, 'archive', commit], stdout=stream, check=True)
    with tarfile.open(archive) as tar:
        for member in tar.getmembers():
            dest = (temp / member.name).resolve()
            if not dest.is_relative_to(temp.resolve()) or not (member.isfile() or member.isdir()):
                raise ValueError('source snapshot needs plain files/directories: ' + member.name)
        tar.extractall(temp)
    archive.unlink()
    readonly(temp)
    temp.rename(final)
    return str(final)
