"""Absolute-path device entrypoint, also included in installed packages."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from opdev.cli import main

raise SystemExit(main(['device', *sys.argv[1:]]))
