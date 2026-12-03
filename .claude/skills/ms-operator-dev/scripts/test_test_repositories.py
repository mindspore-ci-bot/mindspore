"""Offline path-configuration checks; no Git, framework or device initialization."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
from contextlib import ExitStack
import unittest
from unittest.mock import patch

import test_repositories as config


class RepositoryConfigTests(unittest.TestCase):
    """Offline RepositoryConfigTests contract checks."""
    def setUp(self):
        self.temp = ExitStack()
        self.addCleanup(self.temp.close)
        self.root = Path(self.temp.enter_context(tempfile.TemporaryDirectory()))
        self.file = self.root / 'config/test-repositories.json'
        self.pta = self.root / 'pta'
        self.atk = self.root / 'atk'
        self.pta.mkdir()
        self.atk.mkdir()

    def invoke(self, *args):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            code = config.main(list(args))
        return code, json.loads(stream.getvalue())

    def test_first_use_requests_both_paths_without_writing(self):
        code, report = self.invoke('check', '--config', str(self.file))
        self.assertEqual(code, 2)
        self.assertTrue(report['request_user_input'])
        self.assertFalse(self.file.exists())
        self.assertIn('PTA', report['error'])
        self.assertIn('ATK', report['error'])

    def test_explicit_configuration_and_reuse(self):
        code, _ = self.invoke('configure', '--config', str(self.file),
                              '--pta-root', str(self.pta), '--atk-root', str(self.atk))
        self.assertEqual(code, 0)
        code, report = self.invoke('check', '--config', str(self.file))
        self.assertEqual(code, 0)
        self.assertFalse(report['request_user_input'])
        self.assertEqual(report['repositories'], {'pta': str(self.pta), 'atk': str(self.atk)})

    def test_moved_directory_is_not_silently_rediscovered(self):
        config.configure(self.file, {'pta_root': str(self.pta), 'atk_root': str(self.atk)})
        self.atk.rename(self.root / 'new-atk')
        code, report = self.invoke('check', '--config', str(self.file))
        self.assertEqual(code, 2)
        self.assertIn('atk', report['errors'])
        self.assertNotIn('atk', report['repositories'])

    def test_partial_configuration_only_allows_explicit_selected_kind(self):
        config.configure(self.file, {'pta_root': str(self.pta)})
        self.assertEqual(self.invoke('check', '--config', str(self.file))[0], 2)
        self.assertEqual(self.invoke('check', '--config', str(self.file), '--kind', 'pta')[0], 0)
        config.configure(self.file, {'atk_root': str(self.atk)})
        self.assertEqual(self.invoke('check', '--config', str(self.file))[0], 0)

    def test_portable_paths_and_config_environment_override(self):
        with patch.dict(os.environ, {'OP_TEST_ROOT': str(self.root),
                                     'MS_OPERATOR_TEST_CONFIG': str(self.file)}):
            config.configure(self.file, {'pta_root': '../pta', 'atk_root': '${OP_TEST_ROOT}/atk'})
            code, report = self.invoke('check')
        self.assertEqual(code, 0)
        self.assertEqual(report['repositories'], {'pta': str(self.pta), 'atk': str(self.atk)})
        self.assertEqual(json.loads(self.file.read_text())['pta_root'], '../pta')

    def test_invalid_configuration_and_undefined_variable(self):
        self.file.parent.mkdir()
        self.file.write_text('{bad JSON')
        self.assertEqual(self.invoke('check', '--config', str(self.file))[0], 2)
        self.file.write_text(json.dumps({'schema_version': 1, 'pta_root': '${MISSING_OP_TEST_ENV}/pta'}))
        with patch.dict(os.environ, {}, clear=True):
            code, report = self.invoke('check', '--config', str(self.file), '--kind', 'pta')
        self.assertEqual(code, 2)
        self.assertIn('环境变量', report['errors']['pta'])

    def test_invalid_update_does_not_overwrite_existing_configuration(self):
        config.configure(self.file, {'pta_root': str(self.pta), 'atk_root': str(self.atk)})
        before = self.file.read_bytes()
        code, report = self.invoke('configure', '--config', str(self.file),
                                   '--pta-root', str(self.root / 'absent'))
        self.assertEqual(code, 2)
        self.assertTrue(report['request_user_input'])
        self.assertEqual(before, self.file.read_bytes())


if __name__ == '__main__':
    unittest.main()
