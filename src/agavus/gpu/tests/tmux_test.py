"""The session survives a closed terminal: it runs in tmux and is never started twice."""

import shutil
import subprocess
import uuid
from pathlib import Path

import pytest

from agavus.gpu import remote, tmux

needs_tmux = pytest.mark.skipif(shutil.which("tmux") is None, reason="tmux not installed")


def test_the_tmux_copy_runs_here_and_keeps_its_arguments() -> None:
  line = tmux.command(["train", "--steps", "12", "--max-price", "9.5"], Path("/repo dir"))
  assert line.startswith("cd '/repo dir' && uv run python -m agavus.gpu train --steps 12")
  assert "--max-price 9.5 --here;" in line
  assert line.endswith("exec $SHELL")


@needs_tmux
def test_busy_until_the_session_marks_itself_finished() -> None:
  name = f"agavus-test-{uuid.uuid4().hex[:8]}"
  assert not tmux.busy(name)
  subprocess.run(["tmux", "new-session", "-d", "-s", name, "sleep", "30"], check=True)
  try:
    assert tmux.busy(name)
    subprocess.run(["tmux", "set-option", "-t", f"={name}:", tmux.FINISHED, "1"], check=True)
    assert not tmux.busy(name)
  finally:
    subprocess.run(["tmux", "kill-session", "-t", f"={name}"], check=False)
  assert not tmux.busy(name)


def test_machine_sessions_have_tmux_safe_names() -> None:
  assert remote.session_name("agathe-sft-03c1ee7d-e1.5") == "agathe-agathe-sft-03c1ee7d-e1_5"
  assert "tmux new-session -d -s agathe-agathe-sft-x-e1 " in remote.start_training(
    "agathe-sft-x-e1", "--epochs 1"
  )
