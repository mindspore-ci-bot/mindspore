import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
from opdev import test_process


class RegistryOrigin(unittest.TestCase):
    def test_hashing_registry_does_not_count_as_test_read(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);package=root/'runtime/mindspore';package.mkdir(parents=True)
            module=package/'__init__.py';module.write_text('')
            lib=package/'libmindspore.so';lib.write_bytes(b'fixture')
            registry=root/'registry.yaml';registry.write_text('op: true')
            ms=types.ModuleType('mindspore');ms.__file__=str(module)
            original=Path.read_text
            def read(path,*args,**kwargs):
                if str(path)=='/proc/self/maps':return '0000-0001 r-xp 0000 00:00 0 '+str(lib)+'\n'
                return original(path,*args,**kwargs)
            with patch.dict(sys.modules,mindspore=ms),patch.dict(os.environ,OPDEV_EXPECTED_REGISTRY=str(registry)),patch.object(Path,'read_text',read):
                test_process._REGISTRY_READS.discard(str(registry))
                self.assertFalse(test_process.verify_loaded(root)['parity_registry']['opened'])
                self.assertFalse(test_process.verify_loaded(root)['parity_registry']['opened'])
                registry.read_text()
                self.assertTrue(test_process.verify_loaded(root)['parity_registry']['opened'])
