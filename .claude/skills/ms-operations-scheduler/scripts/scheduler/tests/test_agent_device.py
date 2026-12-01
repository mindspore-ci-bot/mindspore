import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from opdev import agent


class AgentDevice(unittest.TestCase):
    def test_development_device_does_not_change_workspace_permissions(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            handoff_path = root / 'handoff.json'
            result = root / 'result.json'
            task = root / 'task.json'
            for stage, device in (('develop', '5'), ('develop', ''), ('analyze', '5')):
                handoff_path.write_text(json.dumps({'stage': stage, 'operator_task_json': str(task)}))
                env = {'OPDEV_HANDOFF': str(handoff_path), 'OPDEV_RESULT': str(result)}
                if device:
                    env['OPDEV_PHYSICAL_DEVICE'] = device
                with patch.dict(os.environ, env, clear=True), patch.object(agent.subprocess, 'run') as run:
                    run.return_value.returncode = 0
                    self.assertEqual(agent.main(), 0)
                    command = run.call_args.args[0]
                self.assertNotIn('--dangerously-bypass-approvals-and-sandbox', command)
                self.assertEqual(command[command.index('--sandbox') + 1], 'workspace-write')


if __name__ == '__main__':
    unittest.main()
