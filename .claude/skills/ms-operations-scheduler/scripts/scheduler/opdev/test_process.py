"""Execute a Python test in-process and verify actual MindSpore import/library origins."""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys

from opdev.util import digest, save

_REGISTRY_READS=set()
_REGISTRY_HASHING=False

def _track_registry(event,args):
    expected=os.environ.get('OPDEV_EXPECTED_REGISTRY')
    if event=='open' and not _REGISTRY_HASHING and expected and args and isinstance(args[0],(str,bytes)):
        path=Path(os.fsdecode(args[0])).resolve()
        mode=args[1] if len(args)>1 else None
        flags=args[2] if len(args)>2 else 0
        if path==Path(expected).resolve() and ((isinstance(mode,str) and 'r' in mode) or (mode is None and not flags & (os.O_WRONLY|os.O_RDWR))):
            _REGISTRY_READS.add(str(path))

sys.addaudithook(_track_registry)


def verify_parity_sources():
    expected = os.environ.get('OPDEV_PARITY_SNAPSHOT')
    if not expected:
        return {}
    root = Path(expected).resolve()
    modules = {}
    for name, module in list(sys.modules.items()):
        filename = getattr(module, '__file__', None)
        if not filename:
            continue
        path = Path(filename).resolve()
        if name.startswith('tests.st.pta_parity') or '/tests/st/pta_parity/' in str(path):
            if not path.is_relative_to(root):
                raise ValueError('PTA comparison framework outside task test snapshot: ' + str(path))
            if path.is_file():
                modules[str(path)] = digest(path)
    return {'parity_snapshot': str(root), 'parity_modules': modules}


def verify_loaded(root):
    global _REGISTRY_HASHING
    runtime = (Path(root) / 'runtime').resolve()
    modules = []
    for name, module in list(sys.modules.items()):
        if name == 'mindspore' or name.startswith('mindspore.'):
            filename = getattr(module, '__file__', None)
            if filename:
                path = Path(filename).resolve()
                if not path.is_relative_to(runtime):
                    raise ValueError('MindSpore module outside frozen runtime: ' + str(path))
                modules.append(str(path))
    if not modules:
        raise ValueError('test never imported MindSpore')
    libs = set()
    for line in Path('/proc/self/maps').read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) != 6 or not fields[5].startswith('/'):
            continue
        raw = fields[5]
        candidate = Path(raw)
        package = Path(sys.modules['mindspore'].__file__).resolve().parent
        if (candidate.name.startswith('libmindspore') or candidate.is_relative_to(package)
                or '/mindspore/lib/' in raw or (candidate.parent.name == 'mindspore' and '.so' in candidate.name)):
            if raw.endswith(' (deleted)'):
                raise ValueError('loaded deleted MindSpore library')
            path = Path(raw).resolve()
            if not path.is_relative_to(runtime):
                raise ValueError('MindSpore shared library outside artifact: ' + str(path))
            libs.add(path)
    if not libs:
        raise ValueError('no MindSpore native libraries observed')
    registry=os.environ.get('OPDEV_EXPECTED_REGISTRY')
    registry_evidence={}
    if registry:
        path=Path(registry).resolve()
        opened=str(path) in _REGISTRY_READS
        _REGISTRY_HASHING=True
        try:
            registry_digest=digest(path)
        finally:
            _REGISTRY_HASHING=False
        registry_evidence={'parity_registry':{'path':str(path),'sha256':registry_digest,'opened':opened}}
    return {**registry_evidence, **verify_parity_sources(), 'mindspore_path': sys.modules['mindspore'].__file__,
            'module_count': len(modules), 'loaded_artifacts': [{'path': str(p), 'sha256': digest(p)} for p in sorted(libs)]}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--artifact', required=True)
    parser.add_argument('--report', required=True)
    parser.add_argument('--device-target', choices=('Ascend', 'CPU', 'GPU'))
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--module');group.add_argument('--script')
    parser.add_argument('args', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    sys.path.insert(0, str((Path(args.artifact) / 'runtime').resolve()))
    command_args = args.args[1:] if args.args[:1] == ['--'] else args.args
    sys.argv = [args.module or args.script, *command_args]
    code = 0
    try:
        if args.device_target:
            import mindspore as ms
            ms.set_device(args.device_target, int(os.environ.get('DEVICE_ID', '0')))
        if args.module:
            runpy.run_module(args.module, run_name='__main__', alter_sys=True)
        else:
            runpy.run_path(args.script, run_name='__main__')
    except SystemExit as exc:
        # SystemExit(None) means a normal return from the runner entry point.
        if exc.code is None:
            code = 0
        elif isinstance(exc.code, int):
            code = exc.code
        else:
            code = 1
    except Exception:
        code = 1
        raise
    finally:
        try:
            report = verify_loaded(args.artifact)
            report.update(exit_code=code, artifact=str(Path(args.artifact).resolve()))
            save(args.report, report)
        except Exception as exc:
            save(args.report, {'exit_code': code, 'origin_error': str(exc)})
            code = 2
    return code

if __name__ == '__main__':
    raise SystemExit(main())
