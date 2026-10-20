"""Check native command routing and stop-before-merge behavior without compilation."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[4]


class NativeBuildFlowTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name in ('scripts/packaging', 'third_party/torch_npu/ci', 'bin'):
            (self.root / name).mkdir(parents=True)
        shutil.copy2(ROOT / 'scripts/build_unified.sh', self.root / 'scripts/build_unified.sh')
        self.write('bin/git', '#!/bin/bash\nprintf "git %s\\n" "$*" >> "$TRACE"\n', executable=True)
        self.write('torch.py', 'class _C:\n    _GLIBCXX_USE_CXX11_ABI = True\n')
        self.write('build.sh', '''#!/bin/bash
printf 'mindspore %s ABI=%s\n' "$*" "${_GLIBCXX_USE_CXX11_ABI:-unset}" >> "$TRACE"
[[ "${FAIL_STAGE:-}" != ms ]] || exit 17
mkdir -p output
printf native-ms > output/mindspore-test.whl
''')
        self.write('third_party/torch_npu/ci/build.sh', '''#!/bin/bash
printf 'pta %s ABI=%s\n' "$*" "${_GLIBCXX_USE_CXX11_ABI:-unset}" >> "$TRACE"
[[ "${FAIL_STAGE:-}" != pta ]] || exit 18
mkdir -p dist
printf native-pta > dist/torch_npu-test.whl
''')
        self.write('scripts/packaging/merge_whl.py', '''import os, pathlib, sys
with open(os.environ['TRACE'], 'a') as f:
    f.write('merge ' + ' '.join(sys.argv[1:]) + '\\n')
assert pathlib.Path(sys.argv[-1]).read_text() == 'native-ms'
assert pathlib.Path(sys.argv[sys.argv.index('--module-wheel') + 1]).read_text() == 'native-pta'
''')
        self.env = dict(os.environ, PATH=str(self.root / 'bin') + ':' + os.environ['PATH'],
                        TRACE=str(self.root / 'trace'), MS_PYTHON_EXECUTABLE=sys.executable)
        self.env.pop('_GLIBCXX_USE_CXX11_ABI', None)

    def write(self, name, contents, executable=False):
        path = self.root / name
        path.write_text(contents)
        if executable:
            path.chmod(0o755)

    def run_build(self, *args):
        result = subprocess.run(['bash', str(self.root / 'scripts/build_unified.sh'), *args],
                                env=self.env, capture_output=True, text=True, timeout=30)
        trace = (self.root / 'trace').read_text()
        return result, trace

    def test_native_options_and_abi_are_separate(self):
        result, trace = self.run_build('--torch=2.13.0', '--disable_fxrt', '-e', 'ascend', '-j4')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('mindspore -e ascend -j4 ABI=unset', trace)
        self.assertIn('--torch=2.13.0 --disable_fxrt ABI=1', trace)
        self.assertLess(trace.index('mindspore '), trace.index('pta '))
        self.assertLess(trace.index('pta '), trace.index('merge '))

    def test_prepare_only_needs_no_python_or_build(self):
        self.env['MS_PYTHON_EXECUTABLE'] = '/no/python'
        result, trace = self.run_build('--prepare-only')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(trace, 'git submodule update --init --recursive -- third_party/torch_npu\n')

    def test_failed_native_build_never_merges(self):
        for stage, code in (('ms', 17), ('pta', 18)):
            with self.subTest(stage=stage):
                self.env['FAIL_STAGE'] = stage
                result, trace = self.run_build()
                self.assertEqual(result.returncode, code, result.stderr)
                self.assertNotIn('merge ', trace)

    def test_incompatible_torch_abi_fails_before_compilation(self):
        self.env['_GLIBCXX_USE_CXX11_ABI'] = '0'
        result, trace = self.run_build()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('ABI override', result.stderr)
        self.assertNotIn('mindspore ', trace)


if __name__ == '__main__':
    unittest.main()
