"""Thirdparty SDK bridge build: honest about the boundary of what it proves."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from opdev import artifact
from opdev.util import digest, format_argv, git, save
from opdev.thirdparty import ThirdpartyError, is_thirdparty, load_plan, validate, execution_fingerprint


MANIFEST = 'manifest.json'


def _values(config, task, spec, request):
    directory = Path(request['directory'])
    build_repo = request.get('build_slot') or spec['worktree']
    return {'worktree': spec['worktree'], 'build_repo': build_repo, 'attempt': str(directory),
            'python': config.get('python', sys.executable), 'task_id': task['id'],
            'revision': task['revision'], 'commit': task.get('commit_sha') or '',
            'device': request.get('device', ''), 'bridge': str(directory / 'bridge'),
            'build_cache': str(Path(build_repo) / '.opdev' / 'thirdparty-sdk' / task['id'])}


def build_environment(config, values):
    """Keep objects in the reserved slot and share the configured compiler cache."""
    env = dict(os.environ, OPDEV_BUILD_CACHE=values['build_cache'],
               BUILD_JOBS=str(config.get('machine_build', {}).get('jobs', 8)))
    cache = config.get('machine_build', {}).get('ccache', {})
    if cache.get('enabled'):
        executable = shutil.which(cache.get('executable', 'ccache'), path=env.get('PATH'))
        if not executable:
            raise ThirdpartyError('configured ccache executable is unavailable', 'build_config', 'ccache')
        env.update(CMAKE_C_COMPILER_LAUNCHER=executable, CMAKE_CXX_COMPILER_LAUNCHER=executable,
                   CCACHE_BASEDIR=str(Path(values['build_repo']).resolve()))
        for key, name in (('config_file', 'CCACHE_CONFIGPATH'), ('directory', 'CCACHE_DIR')):
            if cache.get(key):
                env[name] = cache[key]
    return env


def verify_cache(values, env):
    path = Path(values['build_cache']) / 'CMakeCache.txt'
    if not path.is_file():
        raise ThirdpartyError('SDK build must preserve its CMake cache at OPDEV_BUILD_CACHE',
                              'build_config', 'build_cache')
    entries = {}
    for line in path.read_text().splitlines():
        if not line.startswith(('#', '//')) and ':' in line and '=' in line:
            key, value = line.split('=', 1)
            entries[key.split(':', 1)[0]] = value
    launcher = env.get('CMAKE_CXX_COMPILER_LAUNCHER')
    if launcher and entries.get('CMAKE_CXX_COMPILER_LAUNCHER') != launcher:
        raise ThirdpartyError('SDK CMake cache did not enable the configured ccache launcher',
                              'build_config', 'ccache')
    if entries.get('WORKTREE') and Path(entries['WORKTREE']).resolve() != Path(values['build_repo']).resolve():
        raise ThirdpartyError('SDK build must compile from its reserved fixed slot',
                              'build_config', 'build_cache')
    return {'directory': values['build_cache'], 'cmake_cache_sha256': digest(path),
            'ccache_launcher': launcher, 'ccache_config': env.get('CCACHE_CONFIGPATH')}


def verify_inputs(build):
    for ref in build.get('inputs', []):
        path = Path(ref['path'])
        if not path.is_file() or digest(path) != ref.get('sha256'):
            raise ThirdpartyError('declared build input is missing or changed: ' + str(path),
                                  'build_config', 'build_input')


def sdk_probe(build, values, directory):
    """Validate the installed MindSpore core separately from the bridge artifact."""
    probe = build['sdk_probe']
    report = Path(format_argv([probe['report']], values)[0])
    argv = format_argv(probe['argv'], values)
    with (directory / 'sdk-probe.log').open('wb') as log:
        result = subprocess.run(argv, cwd=values['attempt'], stdout=log, stderr=subprocess.STDOUT,
                                timeout=probe.get('timeout', 300), check=False)
    if result.returncode:
        raise ThirdpartyError('installed MindSpore SDK probe failed with exit ' + str(result.returncode),
                              'environment', 'sdk_probe')
    if not report.is_file():
        raise ThirdpartyError('SDK probe wrote no report: ' + str(report), 'environment', 'sdk_probe')
    data = json.loads(report.read_text())
    path = Path(data.get('mindspore_path', ''))
    if not path.is_file():
        raise ThirdpartyError('SDK probe did not record a real MindSpore path', 'environment', 'sdk_probe')
    core = {'path': str(path), 'sha256': digest(path),
            'version': data.get('version'), 'python': data.get('python'),
            'report': {'path': str(report), 'sha256': digest(report)}}
    if data.get('mindspore_sha256') and data['mindspore_sha256'] != core['sha256']:
        raise ThirdpartyError('reported MindSpore hash differs from the probed file',
                              'runtime_origin', 'sdk_probe')
    core['libraries'] = core_libraries(path)
    if not core['libraries']:
        raise ThirdpartyError('installed MindSpore core exposes no shared library to bind',
                              'environment', 'sdk_core')
    return core


def core_libraries(init_path):
    """The actual MindSpore core/backend shared libraries, hashed from the installed SDK."""
    import re
    package = Path(init_path).resolve().parent
    candidates = []
    for directory in (package / 'lib', package / 'lib' / 'plugin', package / 'lib' / 'plugin' / 'ascend'):
        if directory.is_dir():
            candidates.extend(path for path in directory.glob('*.so*') if path.is_file())
    names = sorted({str(path.resolve()): digest(path) for path in candidates}.items())
    return [{'path': name, 'sha256': sha} for name, sha in names]


def freeze(config, task, spec, request, bridge, core, receipt):
    """Freeze the bridge plus a usable MS overlay; the SDK core stays external."""
    worktree = Path(spec['worktree'])
    package = worktree / 'mindspore' / 'python' / 'mindspore'
    source = package / 'msa_thirdparty'
    shipped = ['__init__.py', '_extension.py']
    missing = [name for name in shipped if not (source / name).is_file()]
    if missing:
        raise ThirdpartyError('operator worktree lacks the shared overlay sources: ' + ','.join(missing),
                              'test_assets', 'overlay')
    final = Path(config['state']) / 'artifacts' / (request['id'] + '-bridge')
    temp = final.with_name(final.name + '.tmp')
    if temp.exists():
        shutil.rmtree(temp)
    temp.mkdir(parents=True)
    bridge_dir = temp / 'bridge'
    bridge_dir.mkdir()
    copied = []
    for path in sorted(bridge):
        path = Path(path)
        target = bridge_dir / path.name
        shutil.copy2(path, target)
        if digest(path) != digest(target):
            raise ThirdpartyError('bridge copy changed: ' + str(path), 'artifact_freeze', 'freeze')
        copied.append(str(target.relative_to(temp)))
    # Minimal importable overlay: real package init + loader + the built extension.
    # Everything else (core libraries, msadapter) still comes from the installed SDK.
    overlay = temp / 'overlay' / 'mindspore' / 'msa_thirdparty'
    overlay.mkdir(parents=True)
    for name in shipped:
        target = overlay / name
        shutil.copy2(source / name, target)
        copied.append(str(target.relative_to(temp)))
    extension = next(Path(name) for name in copied if Path(name).suffix == '.so' or
                     Path(name).name.startswith('_ms_ops'))
    shutil.copy2(temp / extension, overlay / extension.name)
    copied.append(str((overlay / extension.name).relative_to(temp)))
    # Import only msadapter at top level. Inserting the full mindspore source
    # package directory would shadow stdlib names such as context, logging etc.
    adapter_source = package / 'msadapter'
    if not (adapter_source / '__init__.py').is_file():
        raise ThirdpartyError('worktree lacks the msadapter source package: ' + str(adapter_source),
                              'test_assets', 'overlay')
    aliases = temp / 'adapter-imports'
    aliases.mkdir()
    (aliases / 'msadapter').symlink_to(adapter_source, target_is_directory=True)
    relative = str(overlay.relative_to(temp))
    if not (temp / relative / '_extension.py').is_file():
        raise ThirdpartyError('overlay staging lost its loader', 'artifact_freeze', 'freeze')
    save(temp / 'build-receipt.json', receipt)
    save(temp / 'sdk-core.json', core)
    save(temp / 'overlay.json', {
        'adapter_path': str(final / 'adapter-imports'),
        'mindspore_path': str(final / 'overlay' / 'mindspore'),
        'extension_module': 'mindspore.msa_thirdparty._ms_ops',
        'extension_file': str((overlay / extension.name).relative_to(temp)),
        'sdk_core': core['path'],
        'note': 'adapter-path supplies msadapter from the operator worktree; mindspore-path overlays '
                'only msa_thirdparty so the real MS core libraries remain the installed SDK.'})
    third = [named for named in copied]
    manifest = {'kind': 'thirdparty_bridge', 'task': task['id'], 'revision': task['revision'],
                'commit': task['commit_sha'], 'operator': spec['operator'],
                'files': {name: {'sha256': digest(temp / name)} for name in third},
                'external_sdk': core,
                'build_plan_fingerprint': receipt.get('plan_fingerprint'),
                'overlay': {'adapter_path': 'adapter-imports',
                            'adapter_source': str(adapter_source.resolve()),
                            'mindspore_path': 'overlay/mindspore',
                            'extension_module': 'mindspore.msa_thirdparty._ms_ops',
                            'extension_file': str((overlay / extension.name).relative_to(temp))},
                'full_wheel_built': False,
                'boundary': 'bridge validates only the extension; the MindSpore core is the installed SDK '
                            'recorded in sdk-core.json and re-verified at test time'}
    save(temp / MANIFEST, manifest)
    artifact.readonly(temp)
    if final.exists():
        raise ThirdpartyError('artifact path already exists: ' + str(final), 'artifact_freeze', 'freeze')
    temp.rename(final)
    return str(final), manifest


def verify(path, task, spec):
    root = Path(path)
    data = json.loads((root / MANIFEST).read_text())
    if data.get('kind') != 'thirdparty_bridge' or data.get('task') != task['id'] or \
            data.get('revision') != task['revision'] or data.get('commit') != task['commit_sha']:
        raise ThirdpartyError('bridge artifact belongs to another task/revision', 'runtime_origin', 'artifact')
    for name, entry in data.get('files', {}).items():
        if not (root / name).is_file() or digest(root / name) != entry['sha256']:
            raise ThirdpartyError('bridge artifact changed after publication: ' + name,
                                  'runtime_origin', 'artifact')
    core = data.get('external_sdk') or {}
    if not Path(core.get('path', '')).is_file() or digest(core['path']) != core.get('sha256'):
        raise ThirdpartyError('installed MindSpore core changed or is missing', 'environment', 'sdk_core')
    libraries = core.get('libraries') or []
    if not libraries:
        raise ThirdpartyError('bridge artifact recorded no MindSpore core libraries',
                              'runtime_origin', 'sdk_core')
    for entry in libraries:
        path = Path(entry['path'])
        if not path.is_file() or digest(path) != entry.get('sha256'):
            raise ThirdpartyError('installed MindSpore core library changed: ' + str(path),
                                  'environment', 'sdk_core')
    overlay = data.get('overlay') or {}
    if not overlay.get('adapter_path') or not overlay.get('mindspore_path'):
        raise ThirdpartyError('bridge artifact records no test overlay layout', 'runtime_origin', 'overlay')
    ms_package = (root / overlay['mindspore_path']).resolve()
    if not ms_package.is_relative_to(root.resolve()) or not (ms_package / 'msa_thirdparty' / '_extension.py').is_file():
        raise ThirdpartyError('overlay mindspore package is missing its msa_thirdparty loader',
                              'runtime_origin', 'overlay')
    extension = (root / overlay['extension_file']).resolve()
    if not extension.is_file() or not extension.is_relative_to(root.resolve()):
        raise ThirdpartyError('overlay extension is missing from the artifact', 'runtime_origin', 'overlay')
    alias_root = (root / overlay['adapter_path']).resolve()
    alias = alias_root / 'msadapter'
    expected_source = (Path(spec['worktree']) / 'mindspore/python/mindspore/msadapter').resolve()
    if not alias_root.is_relative_to(root.resolve()) or not alias.is_symlink() or \
            alias.resolve() != expected_source or overlay.get('adapter_source') != str(expected_source):
        raise ThirdpartyError('safe msadapter alias is missing or points outside this operator worktree',
                              'environment', 'overlay')
    if data.get('full_wheel_built') is not False:
        raise ThirdpartyError('bridge artifact must not claim a full wheel build', 'runtime_origin', 'artifact')
    return data


def run(config, task, spec, request):
    directory = Path(request['directory'])
    worktree = Path(spec['worktree'])
    if git(worktree, 'rev-parse', 'HEAD') != task['commit_sha']:
        raise ThirdpartyError('development source changed before build', 'implementation', 'source')
    plan, _ = load_plan(Path(config['state']) / 'tasks' / task['id'])
    validate(plan, spec, config.get('source_snapshots', {}), 'build')
    build = plan['build']
    verify_inputs(build)
    fingerprint = execution_fingerprint(plan, 'build')
    values = _values(config, task, spec, request)
    if git(values['build_repo'], 'rev-parse', 'HEAD') != task['commit_sha']:
        raise ThirdpartyError('reserved build slot differs from the operator commit',
                              'build_config', 'build_source')
    env = build_environment(config, values)
    argv = format_argv(build['argv'], values)
    # Declared execution inputs are the files the build invokes. Two kinds are produced by the
    # build itself and can only be verified after it runs: anything inside the bridge output
    # directory, and the SDK probe report (written by sdk_probe after the bridge build).
    # Everything else must already be present before execution starts.
    bridge_root = Path(values['bridge'])
    probe_report = None
    if build.get('sdk_probe'):
        probe_report = Path(format_argv([build['sdk_probe']['report'], ], values)[0])
    deferred_inputs = []
    for name in build.get('execution_inputs', []):
        path = Path(format_argv([name], values)[0])
        if probe_report is not None and path == probe_report:
            deferred_inputs.append((name, path))
        elif not path.is_relative_to(bridge_root):
            if not path.exists():
                raise ThirdpartyError('declared build execution input is missing: ' + name,
                                      'build_config', 'build_input')
        else:
            deferred_inputs.append((name, path))
    started = __import__('time').time_ns()
    with (directory / 'build.log').open('wb') as log:
        completed = subprocess.run(argv, cwd=build.get('cwd', '{attempt}') and
                                   format_argv([build.get('cwd', '{attempt}')], values)[0],
                                   stdout=log, stderr=subprocess.STDOUT,
                                   timeout=build.get('timeout', 3600), check=False, env=env)
    if completed.returncode:
        raise ThirdpartyError('SDK bridge build failed with exit ' + str(completed.returncode),
                              'build_config', 'bridge_build')
    output = Path(format_argv([build['bridge_output']['path']], values)[0])
    if not output.is_file():
        raise ThirdpartyError('bridge build produced no extension at ' + str(output),
                              'build_config', 'bridge_output')
    if output.stat().st_mtime_ns < started:
        # An incremental rebuild legitimately prints 'ninja: no work to do' and re-copies an
        # unchanged object. That is only acceptable when the log proves the target was already
        # up to date AND the extension is newer than every declared source input, so a modified
        # source can never ride along with a stale object.
        log_text = (directory / 'build.log').read_text(errors='ignore') if (directory / 'build.log').is_file() else ''
        if 'no work to do' not in log_text:
            raise ThirdpartyError('bridge build produced no fresh extension at ' + str(output),
                                  'build_config', 'bridge_output')
        sources = [Path(ref['path']) for ref in build.get('inputs', [])
                   if Path(ref['path']).is_file()
                   and Path(ref['path']).suffix in ('.cpp', '.cc', '.c', '.h', '.hpp')]
        if sources and output.stat().st_mtime_ns < max(path.stat().st_mtime_ns for path in sources):
            raise ThirdpartyError('cached extension is older than a declared source file: ' + str(output),
                                  'build_config', 'bridge_output')
    cache = verify_cache(values, env)
    core = sdk_probe(build, values, directory)
    for name, path in deferred_inputs:
        if not path.exists():
            raise ThirdpartyError('build declared execution input that the build never produced: ' + name,
                                  'build_config', 'build_input')
    if execution_fingerprint(plan, 'build') != fingerprint:
        raise ThirdpartyError('build inputs changed during compilation', 'build_config', 'build_input')
    if Path(core['path']).resolve().is_relative_to(Path(config['state']) / 'artifacts'):
        raise ThirdpartyError('SDK probe resolved MindSpore from an artifact instead of the installed SDK',
                              'runtime_origin', 'sdk_core')
    receipt = {'kind': 'sdk_bridge', 'argv': argv, 'exit_code': completed.returncode,
               'plan_fingerprint': fingerprint,
               'commit': task['commit_sha'], 'output': {'path': str(output), 'sha256': digest(output)},
               'inputs': {ref['path']: ref['sha256'] for ref in build['inputs']},
               'full_wheel_built': False, 'log': str(directory / 'build.log'),
               'sdk_core': core, 'build_cache': cache}
    artifact_path, manifest = freeze(config, task, spec, request, [output], core, receipt)
    save(Path(config['state']) / 'tasks' / task['id'] / 'thirdparty-build.json', receipt)
    return artifact_path, receipt


def main():
    request = json.loads(Path(os.environ['OPDEV_REQUEST']).read_text())
    config, task, spec = request['config'], request['task'], request['spec']
    try:
        artifact_path, receipt = run(config, task, spec, request)
        save(os.environ['OPDEV_RESULT'], {
            'status': 'passed', 'summary': 'SDK bridge built and frozen; installed MindSpore core verified separately',
            'artifact': artifact_path, 'bridge_sha256': receipt['output']['sha256'],
            'full_wheel_built': False,
            'evidence': [str(Path(config['state']) / 'tasks' / task['id'] / 'thirdparty-build.json'),
                         receipt['log'], str(Path(artifact_path) / MANIFEST)]})
    except ThirdpartyError as exc:
        save(os.environ['OPDEV_RESULT'], exc.result('blocked' if exc.kind in ('environment',) else 'failed',
                                                    [str(Path(request['directory']) / 'build.log')]))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
