"""Regression coverage for the tracked parser import baseline."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_parser_and_debug_imports_need_no_runtime_stub(tmp_path):
    """A fresh interpreter imports the baseline without creating debug output."""
    code = """
from app.debug.debug_writer import DebugWriter, ensure_debug_dirs
from app.parsers.frame_parser import FrameParser
from app.parsers.chat_parser import ChatParser
from app.pipeline.hand_assembler import HandAssembler

assert DebugWriter.__name__ == "DebugWriter"
assert ensure_debug_dirs.__name__ == "ensure_debug_dirs"
assert FrameParser.__name__ == "FrameParser"
assert ChatParser.__name__ == "ChatParser"
assert HandAssembler.__name__ == "HandAssembler"
"""
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(PROJECT_ROOT), env.get("PYTHONPATH", "")) if part
    )

    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert list(tmp_path.iterdir()) == []
