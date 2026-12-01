"""Keep surviving-worker reservations without scanning every process on exit."""
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from opdev.util import group_alive


class ProcessGroups(unittest.TestCase):
    def process(self, script):
        child = subprocess.Popen([sys.executable, '-c', script], start_new_session=True,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(self.reap, child)
        return child

    @staticmethod
    def reap(child):
        if child.poll() is None:
            child.terminate()
        child.wait(timeout=5)

    def test_reaped_group_does_not_enumerate_host_processes(self):
        child = self.process('pass')
        child.wait(timeout=5)
        with patch.object(Path, 'iterdir', side_effect=AssertionError('unnecessary /proc scan')):
            self.assertFalse(group_alive(child.pid))

    def test_live_group_retains_reservation(self):
        child = self.process('import time; time.sleep(30)')
        self.assertTrue(group_alive(child.pid))

    def test_zombie_only_group_does_not_hold_reservation(self):
        child = self.process('pass')
        # Observe exit without reaping, so signal 0 still sees the zombie group.
        os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT)
        self.assertFalse(group_alive(child.pid))

    def test_uninspectable_group_is_conservatively_retained(self):
        with patch('opdev.util.os.killpg', side_effect=PermissionError):
            self.assertTrue(group_alive(os.getpgrp()))


if __name__ == '__main__':
    unittest.main()
