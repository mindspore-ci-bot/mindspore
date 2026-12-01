import io
from pathlib import Path
import tarfile
import tempfile
import unittest
import zipfile

from opdev.dependency_cache import seed


class DependencyCacheTests(unittest.TestCase):
    def test_release_archives_restore_pristine_source_without_erasing_task_objects(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            reference = root / 'reference'
            for name in ('cares', 'headers'):
                (reference / (name + '-src')).mkdir(parents=True)
                (reference / (name + '-subbuild') / (name + '-populate-prefix') / 'src').mkdir(parents=True)
            tar_path = reference / 'cares-subbuild/cares-populate-prefix/src/release.tar.gz'
            with tarfile.open(tar_path, 'w:gz') as package:
                body = b'original source\n'
                info = tarfile.TarInfo('cares-1/source.cc')
                info.size = len(body)
                package.addfile(info, io.BytesIO(body))
            zip_path = reference / 'headers-subbuild/headers-populate-prefix/src/include.zip'
            with zipfile.ZipFile(zip_path, 'w') as package:
                package.writestr('include/public.h', 'header\n')
                package.writestr('LICENSE', 'license\n')
            target = root / 'target'
            cache = root / 'cache'
            self.assertEqual(seed(reference, target, cache), 2)
            source = target / 'cares-src/source.cc'
            self.assertEqual(source.read_text(), 'original source\n')
            source.write_text('patched source\n')
            generated = target / 'cares-src/_build/CMakeCache.txt'
            generated.parent.mkdir()
            generated.write_text('local task objects')
            self.assertEqual(seed(reference, target, cache), 2)
            self.assertEqual(source.read_text(), 'original source\n')
            self.assertEqual(generated.read_text(), 'local task objects')
            self.assertEqual((target / 'headers-src/include/public.h').read_text(), 'header\n')


if __name__ == '__main__':
    unittest.main()
