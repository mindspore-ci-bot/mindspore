"""Absolute-path device entrypoint, also included in installed packages."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# Package lookup must be installed before importing when invoked by absolute path.
from opdev.cli import main  # pylint: disable=wrong-import-position

raise SystemExit(main(['device', *sys.argv[1:]]))
