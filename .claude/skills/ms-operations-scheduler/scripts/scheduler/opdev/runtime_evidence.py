"""Validate actual child-process imports before accepting a category checkpoint."""
import json
from pathlib import Path
from opdev.util import digest


def verify_reports(config, task, reports, registry=None):
    if not reports:
        raise ValueError('MindSpore tests require actual process origin reports')
    artifact = Path(task['artifact'])
    manifest = json.loads((artifact / 'manifest.json').read_text())
    runtime = (artifact / 'runtime').resolve()
    registry_seen=False
    for path in reports:
        data = json.loads(Path(path).read_text())
        if data.get('origin_error') or data.get('exit_code', 0) != 0 or not data.get('loaded_artifacts'):
            raise ValueError('failed runtime origin verification: ' + str(path))
        for lib in data['loaded_artifacts']:
            relative = str(Path(lib['path']).resolve().relative_to(runtime))
            if manifest['files'].get(relative, {}).get('sha256') != lib['sha256']:
                raise ValueError('runtime library does not match frozen artifact')
        if registry and data.get('parity_registry'):
            ref=data['parity_registry']
            if Path(ref['path']).resolve()!=Path(registry).resolve() or digest(registry)!=ref.get('sha256'):
                raise ValueError('runtime parity registry differs from committed plan')
            registry_seen |= ref.get('opened') is True
        if data.get('parity_modules'):
            expected = Path(config['source_snapshots']['parity']).resolve()
            if Path(data.get('parity_snapshot', '')).resolve() != expected:
                raise ValueError('test used a different parity snapshot')
            for source, expected_hash in data['parity_modules'].items():
                if not Path(source).resolve().is_relative_to(expected) or digest(source) != expected_hash:
                    raise ValueError('test framework source changed or escaped task snapshot')

    if registry and not registry_seen:
        raise ValueError('no actual test-process read of the committed registry was observed')
