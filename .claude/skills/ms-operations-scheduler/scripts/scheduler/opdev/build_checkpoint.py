"""Resume freezing only after verifying the exact successful package and build checkout."""
from pathlib import Path
from opdev import artifact, lifecycle
from opdev.util import digest, git, save


def identity(config, task, repo):
    repo = Path(repo)
    caches = {str(p.relative_to(repo)): digest(p) for p in repo.glob('build*/**/CMakeCache.txt')}
    return {'commit': task['commit_sha'], 'repo': str(repo.resolve()), 'cache': caches,
            'environment': build_environment(config)}


def source_identity(config, source):
    source = Path(source)
    return digest(source) if source.is_file() else artifact.inventory(source)


def path(config, task):
    return lifecycle.root_for(config, task) / 'checkpoints' / 'compiled-package.json'


def save_package(config, task, repo, source):
    save(path(config, task), {'identity': identity(config, task, repo), 'source': str(source),
                             'package': source_identity(config, source)})


def reusable(config, task, repo, source):
    record = lifecycle.read_json(path(config, task), {})
    if not record or record.get('identity') != identity(config, task, repo):
        return False
    if git(repo, 'rev-parse', 'HEAD') != task['commit_sha'] or git(repo, 'status', '--porcelain', '--untracked-files=no'):
        return False
    try:
        return record.get('source') == str(source) and record.get('package') == source_identity(config, source)
    except (OSError, ValueError):
        return False


def normalize_cache(config, repo, attempt):
    """Restore the queue's explicit CMake BOOL policy before official reconfiguration."""
    import re
    cache=Path(repo)/'build/mindspore/CMakeCache.txt'
    options=config.get('build_cache_options', {'ENABLE_TESTCASES':'OFF'})
    if not cache.is_file():return []
    if cache.is_symlink():raise ValueError('build cache must belong to the leased checkout')
    original=cache.read_text();updated=original;changes=[]
    for name,value in options.items():
        if not re.fullmatch(r'[A-Z][A-Z0-9_]*',name) or value not in ('ON','OFF'):
            raise ValueError('build cache policy needs named BOOL options')
        pattern=r'^'+re.escape(name)+r':BOOL=(ON|OFF)$'
        matches=re.findall(pattern,updated,re.M)
        if len(matches)>1:raise ValueError('duplicate CMake cache option: '+name)
        if matches and matches[0]!=value:
            changes.append({'option':name,'before':matches[0],'after':value})
            updated=re.sub(pattern,name+':BOOL='+value,updated,flags=re.M)
    if changes:
        Path(attempt,'CMakeCache.before.txt').write_text(original)
        cache.write_text(updated)
        save(Path(attempt)/'build-config-normalization.json',{'cache':str(cache),'changes':changes,'sha256':digest(cache)})
    return changes


def build_environment(config):
    """Test assets and PR materials are deliberately not compiler inputs."""
    import os
    inputs={p:lifecycle.file_hash(p) for p in config.get('inputs',[])}
    return lifecycle.fingerprint({'command':config.get('build_command'),'machine_build':config.get('machine_build'),
        'profile':config.get('stages',{}).get('build'),'inputs':inputs,
        'environment':config.get('environment'), 'cache_options':config.get('build_cache_options',{'ENABLE_TESTCASES':'OFF'}),
        'host':{k:os.environ.get(k,'') for k in ('LD_LIBRARY_PATH','ASCEND_HOME_PATH','ASCEND_OPP_PATH','CONDA_PREFIX')}})


def compatible_artifact(config, task):
    manifest=artifact.verify(task['artifact'],task)
    saved=manifest.get('build_identity')
    if saved:
        return saved.get('environment')==build_environment(config)
    # Legacy evidence has no separate build identity. Do not silently bless it
    # after an environment/engine migration.
    return manifest.get('config_sha256')==digest(Path(config['state'])/'config.json')
