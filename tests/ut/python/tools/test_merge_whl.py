"""Exercise the public merge command with independently packaged backend fixtures."""
from email.parser import BytesParser
import base64
import csv
import hashlib
import io
import os
from pathlib import Path
import platform
import subprocess
import sys
import sysconfig
import tempfile
import unittest
import zipfile

from packaging.version import Version


ROOT = Path(__file__).resolve().parents[4]
COMMAND = ROOT / 'scripts/build/merge_whl_package.sh'
PYTAG = f'cp{sys.version_info.major}{sys.version_info.minor}'
PLATFORM = sysconfig.get_platform().replace('-', '_').replace('.', '_')


class MergeWheelTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name)
        self.output = self.work / 'output'
        self.output.mkdir()
        (self.output / 'keep.txt').write_text('existing output')
        self.version_before = (ROOT / 'version.txt').read_bytes()

    def wheel(self, name, *, pta=False, legacy=False, gpu=None, version='3.0.0beta',
              tag=PYTAG, platform_tag=PLATFORM, pta_version='2.13.0', pta_binary=b'PTA', omit=None, native=False):
        directory = self.work / name
        directory.mkdir()
        normalized = str(Version(pta_version if native else version))
        distribution = 'torch_npu' if native else 'mindspore'
        filename = directory / f'{distribution}-{normalized}-{tag}-{tag}-{platform_tag}.whl'
        module = 'mindspore.py310' if legacy else 'mindspore'
        payload = {
            'mindspore/__init__.py': b'from .version import __version__\n',
            'mindspore/version.py': f"__version__ = '{version}'\n".encode(),
            'mindspore/.commit_id': b"__commit_id__ = ''input-commit''\n",
            'mindspore/lib/libakg.so': b'old akg',
            f'mindspore/_c_dataengine.{tag}.so': b'engine' * (8 if pta else 1),
        }
        if gpu:
            payload[f'mindspore/lib/plugin/gpu{gpu}/libcuda_ops.so.{gpu}'] = gpu.encode()
            payload[f'mindspore/lib/plugin/libmindspore_gpu.so.{gpu}'] = gpu.encode()
        if pta:
            payload.update({
                'mindspore/lib/plugin/libmindspore_ascend.so.2': b'ascend',
                'mindspore/lib/libmindspore_ge_backend.so': b'GE',
                'torch_npu/__init__.py': b'',
                'torch_npu/version.py': f"__version__ = '{pta_version}'\n".encode(),
                'torch_npu/_C.test.so': pta_binary,
                'torch_npu/bin/helper': b'#!/bin/sh\nexit 0\n',
                'torch_npu/lib/libtorch_npu.so': b'libtorch_npu',
                'torch_npu/lib/libop_plugin_atb.so': b'ATB',
                'torchnpugen/__init__.py': b'',
                'torch_npu/dynamo/torchair/core/_torchair.so': b'torchair',
                'torch_npu/fxrt/_fxrt_api.so': b'fxrt',
                'torch_npu/lib/libtensorpipe.so': b'rpc',
            })
            entries_pta = {'console_scripts': ['msrun=mindspore.parallel.cluster.run:main', 'torch_npu_run=torch_npu.distributed.run:_main'],
                           'torch.backends': ['torch_npu=torch_npu:_autoload'],
                           'torch.distributed.backends': ['hccl=torch_npu:register'],
                           'torch_dynamo_backends': ['npu=torch_npu:backend']}
        if omit:
            del payload[omit]
        if native:
            payload = {name: data for name, data in payload.items() if not name.startswith('mindspore/')}
            payload['future_module/resource.bin'] = b'future component'
        metadata = f'{distribution}-{normalized}.dist-info'
        payload[metadata + '/METADATA'] = f'Metadata-Version: 2.1\nName: {distribution}\nVersion: {normalized}\n'.encode()
        entries = '' if pta else '[console_scripts]\nmsrun=mindspore.parallel.cluster.run:main\nbase-helper=mindspore:helper\n'
        if not pta:
            payload[metadata + '/METADATA'] += b'Provides-Extra: base\nRequires-Dist: base-dependency; extra == "base"\n'
        if pta:
            payload[metadata + '/METADATA'] += f'Provides-Extra: pta\nRequires-Dist: torch=={pta_version}.*; extra == "pta"\nRequires-Dist: pyyaml\n'.encode()
            entries += '\n'.join(f'\n[{group}]\n' + '\n'.join(values)
                                 for group, values in entries_pta.items())
        if native:
            payload[metadata + '/METADATA'] = payload[metadata + '/METADATA'].replace(
                b'Provides-Extra: pta\n', b'').replace(b'; extra == "pta"', b'')
            payload[metadata + '/METADATA'] = payload[metadata + '/METADATA'].replace(
                b'Metadata-Version: 2.1', b'Metadata-Version: 2.4')
            payload[metadata + '/METADATA'] += b'License-File: LICENSE\n'
            payload[metadata + '/licenses/LICENSE'] = b'upstream license'
        payload[metadata + '/top_level.txt'] = b'torch_npu\ntorchnpugen\n' if native else b'mindspore\n'
        payload[metadata + '/entry_points.txt'] = entries.encode()
        payload[metadata + '/WHEEL'] = f'Wheel-Version: 1.0\nTag: {tag}-{tag}-{platform_tag}\n'.encode()
        with zipfile.ZipFile(filename, 'w') as archive:
            for path, data in payload.items():
                destination = path.replace('mindspore/', module + '/', 1) if path.startswith('mindspore/') else path
                info = zipfile.ZipInfo(destination)
                info.external_attr = (0o100755 if path == 'torch_npu/bin/helper' else 0o100644) << 16
                archive.writestr(info, data)
        return filename

    def run_merge(self, *wheels, succeeds=True, module=None, requirements=()):
        expected_filename = wheels[0].name
        previous = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in self.output.glob('*.whl')}
        env = dict(os.environ, PYTHON=sys.executable)
        # A caller's unrelated build variables must not change artifact metadata.
        env['_GLIBCXX_USE_CXX11_ABI'] = 'wrong-host-abi'
        result = subprocess.run(['bash', str(COMMAND), '--output-dir', str(self.output),
                                 *map(str, wheels), *(['--module-wheel', str(module)] if module else []),
                                 *[arg for value in requirements for arg in ('--require', value)]], cwd=self.work, env=env,
                                capture_output=True, text=True, timeout=90)
        self.assertEqual((ROOT / 'version.txt').read_bytes(), self.version_before)
        self.assertEqual((self.output / 'keep.txt').read_text(), 'existing output')
        if not succeeds:
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertEqual(previous, {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                        for p in self.output.glob('*.whl')})
            return result.stdout + result.stderr
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        wheels = list(self.output.glob('*.whl'))
        self.assertEqual(len(wheels), 1)
        wheel = wheels[0]
        self.assertEqual(wheel.name, expected_filename)
        self.assertEqual(Path(str(wheel) + '.sha256').read_text().split()[0], hashlib.sha256(wheel.read_bytes()).hexdigest())
        return wheel

    def test_pta_in_base_with_multiple_gpu_versions_and_legacy_layout(self):
        wheel = self.run_merge(self.wheel('ascend with pta', pta=True),
                               self.wheel('cuda119', gpu='11.9', legacy=True),
                               self.wheel('cuda1110', gpu='11.10'))
        with zipfile.ZipFile(wheel) as archive:
            names = archive.namelist()
            self.assertIn('mindspore/lib/plugin/gpu/libcuda_ops.so.11.9', names)
            self.assertIn('mindspore/lib/plugin/gpu/libcuda_ops.so.11.10', names)
            self.assertNotIn('mindspore/lib/plugin/gpu11.9/libcuda_ops.so.11.9', names)
            self.assertEqual(archive.read('mindspore/_bundled/pta/torch_npu/_C.test.so'), b'PTA')
            self.assertTrue((archive.getinfo('mindspore/_bundled/pta/torch_npu/bin/helper').external_attr >> 16) & 0o111)
            self.assertNotIn('mindspore/lib/libakg.so', names)
            metadata_files = [n for n in names if n.endswith('.dist-info/METADATA')]
            self.assertEqual(len(metadata_files), 1)
            metadata = BytesParser().parsebytes(archive.read(metadata_files[0]))
            self.assertEqual(metadata['Version'], '3.0.0b0')
            self.assertTrue(any(r.startswith('torch==') and 'extra == "pta"' in r
                                for r in metadata.get_all('Requires-Dist')))

    def test_pta_in_supplemental_wheel_preserves_all_components(self):
        wheel = self.run_merge(self.wheel('gpu base', gpu='12.0'), self.wheel('ascend', pta=True))
        with zipfile.ZipFile(wheel) as archive:
            self.assertEqual(archive.read(f'mindspore/_c_dataengine.{PYTAG}.so'), b'engine' * 8)
            info = next(n.removesuffix('METADATA') for n in archive.namelist() if n.endswith('.dist-info/METADATA'))
            metadata = BytesParser().parsebytes(archive.read(info + 'METADATA'))
            self.assertIn('base', metadata.get_all('Provides-Extra'))
            self.assertIn('base-dependency; extra == "base"', metadata.get_all('Requires-Dist'))
            self.assertIn('base-helper', archive.read(info + 'entry_points.txt').decode())
            self.assertEqual(archive.read('mindspore/lib/libmindspore_ge_backend.so'), b'GE')
            self.assertEqual(archive.read('mindspore/_bundled/pta/torch_npu/fxrt/_fxrt_api.so'), b'fxrt')
            self.assertEqual(archive.read('mindspore/_bundled/pta/torch_npu/dynamo/torchair/core/_torchair.so'), b'torchair')
            self.assertEqual(archive.read('mindspore/_bundled/pta/torch_npu/lib/libtensorpipe.so'), b'rpc')

    def test_rejects_missing_pta(self):
        message = self.run_merge(self.wheel('no pta', gpu='11.8'), succeeds=False)
        self.assertIn('At least one input wheel must contain PTA', message)

    def test_native_module_has_no_custom_manifest_and_preserves_future_files(self):
        native = self.wheel('native', pta=True, native=True)
        wheel = self.run_merge(self.wheel('base'), module=native)
        with zipfile.ZipFile(wheel) as archive:
            self.assertEqual(archive.read('mindspore/_bundled/pta/future_module/resource.bin'), b'future component')
            info = next(n.removesuffix('METADATA') for n in archive.namelist() if n.endswith('.dist-info/METADATA'))
            metadata = BytesParser().parsebytes(archive.read(info + 'METADATA'))
            self.assertIn('torch==2.13.0.*; extra == "pta"', metadata.get_all('Requires-Dist'))
            self.assertEqual(archive.read(info + 'modules/torch-npu/licenses/LICENSE'), b'upstream license')
            self.assertEqual(metadata.get_all('License-File'), ['torch-npu/LICENSE'])
            self.assertEqual(archive.read(info + 'licenses/torch-npu/LICENSE'), b'upstream license')
            self.assertEqual(set(archive.read(info + 'top_level.txt').decode().splitlines()),
                             {'mindspore', '_mindspore_pta_path'})
            self.assertEqual(len([n for n in archive.namelist() if n.endswith('.dist-info/METADATA')]), 1)
            self.assertFalse(any(n.startswith(('torch_npu/', 'torchnpugen/')) for n in archive.namelist()))
            entries = archive.read(info + 'entry_points.txt').decode()
            self.assertIn('mindspore-torch-npu-run = torch_npu.distributed.run:_main', entries)
            self.assertNotIn('\ntorch_npu_run =', entries)
            self.assertIn('torch_npu = torch_npu:_autoload', entries)
            self.assertEqual(archive.read('mindspore_pta.pth'), b'import _mindspore_pta_path\n')

    def test_native_hook_and_direct_import_use_the_same_fallback(self):
        wheel = self.run_merge(self.wheel('base'), module=self.wheel('native', pta=True, native=True))
        installed = self.work / 'site-packages'
        with zipfile.ZipFile(wheel) as archive:
            archive.extractall(installed)
        # Model the native import/entry-point protocol without loading hardware libraries.
        (installed / 'mindspore/__init__.py').write_text("raise AssertionError('MindSpore must not initialize')\n")
        torch = installed / 'torch'
        torch.mkdir()
        (torch / '__init__.py').write_text('''import os
from importlib.metadata import entry_points
if os.environ.get('TORCH_DEVICE_BACKEND_AUTOLOAD', '1') == '1':
    for entry in entry_points(group='torch.backends'):
        entry.load()()
''')
        bundled = installed / 'mindspore/_bundled/pta'
        (installed / 'torch_npu/_inductor/__pycache__').mkdir(parents=True)
        (installed / 'torch_npu/_inductor/__pycache__/old.pyc').write_bytes(b'uninstall residue')
        external = self.work / 'external-site'
        external.mkdir()
        pta_init = '''import os, builtins
previous = os.environ.get('TORCH_DEVICE_BACKEND_AUTOLOAD', '1')
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD'] = '0'
import torch
builtins.pta_initializations = getattr(builtins, 'pta_initializations', 0) + 1
SOURCE = {source!r}
def _autoload():
    os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD'] = previous
_autoload()
'''
        (bundled / 'torch_npu/__init__.py').write_text(pta_init.format(source='bundled'))
        for source in ('bundled', 'external'):
            if source == 'external':
                (external / 'torch_npu').mkdir()
                (external / 'torch_npu/__init__.py').write_text(pta_init.format(source='external'))
            for order in ('import torch; import torch_npu', 'import torch_npu; import torch'):
                code = f'''import site, sys, builtins
site.addsitedir({str(installed)!r})
assert not {{'mindspore', 'torch', 'torch_npu'}} & sys.modules.keys()
sys.path.append({str(external)!r})  # A later site directory still beats the fallback.
{order}
assert torch_npu.SOURCE == {source!r}
assert builtins.pta_initializations == 1
assert 'mindspore' not in sys.modules
assert 'mindspore.torch_npu' not in sys.modules
'''
                result = subprocess.run([sys.executable, '-S', '-c', code], cwd=self.work,
                                        capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        # An incomplete external provider must not silently borrow bundled helpers.
        code = f'''import site, sys
site.addsitedir({str(installed)!r})
sys.path.append({str(external)!r})
import torch_npu
import torchnpugen
'''
        result = subprocess.run([sys.executable, '-S', '-c', code], cwd=self.work,
                                capture_output=True, text=True, timeout=30)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("No module named 'torchnpugen'", result.stderr)

    def test_fallback_startup_is_lightweight_and_ignores_unrelated_imports(self):
        wheel = self.run_merge(self.wheel('base'), module=self.wheel('native', pta=True, native=True))
        installed = self.work / 'site-packages'
        with zipfile.ZipFile(wheel) as archive:
            archive.extractall(installed)
        bundled = installed / 'mindspore/_bundled/pta'
        code = f'''import site, sys
site.addsitedir({str(installed)!r})
assert not {{'pathlib', 'mindspore', 'torch', 'torch_npu'}} & sys.modules.keys()
from importlib.machinery import PathFinder
original = PathFinder.find_spec
def reject_unrelated_bundle_lookup(fullname, path=None, target=None):
    assert path != [{str(bundled)!r}], fullname
    return original(fullname, path, target)
PathFinder.find_spec = reject_unrelated_bundle_lookup
import fractions
PathFinder.find_spec = original
# Packages added by future PTA wheels remain discoverable, including namespaces.
import future_module
assert list(future_module.__path__) == [{str(bundled / 'future_module')!r}]
'''
        result = subprocess.run([sys.executable, '-S', '-c', code], cwd=self.work,
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_merger_runs_without_a_source_checkout(self):
        script = self.work / 'merge.py'
        script.write_bytes((ROOT / 'scripts/packaging/merge_whl.py').read_bytes())
        base = self.wheel('base')
        module = self.wheel('native', pta=True, native=True)
        result = subprocess.run([sys.executable, str(script), str(base), '--module-wheel', str(module)],
                                cwd=self.work, capture_output=True, text=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((self.output / base.name).is_file())

    def test_merge_python_does_not_have_to_match_input_wheels(self):
        other_tag = 'cp311' if PYTAG != 'cp311' else 'cp310'
        wheel = self.run_merge(self.wheel('base', tag=other_tag),
                               module=self.wheel('native', pta=True, native=True, tag=other_tag))
        self.assertIn(f'-{other_tag}-{other_tag}-', wheel.name)

    def test_explicit_build_requirement_is_preserved(self):
        wheel = self.run_merge(self.wheel('base'), module=self.wheel('native', pta=True, native=True),
                               requirements=['numpy<2'])
        with zipfile.ZipFile(wheel) as archive:
            info = next(name for name in archive.namelist() if name.endswith('.dist-info/METADATA'))
            self.assertIn('numpy<2', BytesParser().parsebytes(archive.read(info)).get_all('Requires-Dist'))

    def test_native_component_selection_and_tags(self):
        native = self.wheel('without fxrt', pta=True, native=True, omit='torch_npu/fxrt/_fxrt_api.so')
        wheel = self.run_merge(self.wheel('base'), module=native)
        with zipfile.ZipFile(wheel) as archive:
            self.assertNotIn('mindspore/_bundled/pta/torch_npu/fxrt/_fxrt_api.so', archive.namelist())
        bad = self.wheel('wrong module abi', pta=True, native=True, tag='cp999')
        self.assertIn('Incompatible module', self.run_merge(self.wheel('second base'), module=bad, succeeds=False))

    def test_rejects_conflicting_pta_versions_and_native_files(self):
        first = self.wheel('first', pta=True)
        message = self.run_merge(first, self.wheel('other version', pta=True, pta_version='2.14.0'), succeeds=False)
        self.assertIn('Conflicting PTA builds', message)
        message = self.run_merge(first, self.wheel('other native build', pta=True, pta_binary=b'other PTA'), succeeds=False)
        self.assertIn('Conflicting PTA builds', message)

    def test_repeated_native_provider_is_idempotent(self):
        native = self.wheel('native', pta=True, native=True)
        wheel = self.run_merge(self.wheel('base'), module=native)
        with zipfile.ZipFile(wheel) as archive:
            before = {name: archive.read(name) for name in archive.namelist()}
        wheel = self.run_merge(wheel, module=native)
        with zipfile.ZipFile(wheel) as archive:
            self.assertEqual(before, {name: archive.read(name) for name in archive.namelist()})

    def test_identical_pta_providers_are_allowed(self):
        self.run_merge(self.wheel('first', pta=True), self.wheel('same', pta=True, gpu='11.8'))

    def test_preserves_compressed_manylinux_platform_tags(self):
        tag = f'manylinux_2_27_{platform.machine()}.manylinux_2_28_{platform.machine()}'
        wheel = self.run_merge(self.wheel('ascend', pta=True, platform_tag=tag),
                              self.wheel('gpu', gpu='11.8', platform_tag=tag))
        with zipfile.ZipFile(wheel) as archive:
            record = next(name for name in archive.namelist() if name.endswith('.dist-info/RECORD'))
            for name, checksum, size in csv.reader(io.StringIO(archive.read(record).decode())):
                if name == record:
                    continue
                data = archive.read(name)
                self.assertEqual(len(data), int(size))
                expected = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode()
                self.assertEqual(checksum, 'sha256=' + expected)
            metadata = BytesParser().parsebytes(archive.read(record.removesuffix('RECORD') + 'WHEEL'))
            self.assertEqual(set(metadata.get_all('Tag')), {f'{PYTAG}-{PYTAG}-{p}' for p in tag.split('.')})

    def test_rejects_different_mindspore_versions_and_python_tags(self):
        first = self.wheel('first', pta=True)
        message = self.run_merge(first, self.wheel('old', version='2.12.0'), succeeds=False)
        self.assertIn('Incompatible MindSpore version or wheel tags', message)
        message = self.run_merge(first, self.wheel('wrong python', tag='cp999'), succeeds=False)
        self.assertIn('Incompatible MindSpore version or wheel tags', message)


if __name__ == '__main__':
    unittest.main()
