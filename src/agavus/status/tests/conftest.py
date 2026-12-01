"""Shared fixtures for the status tests."""

import stat
from collections.abc import Callable
from pathlib import Path

import pytest

SYSTEM_PATH = "/bin:/usr/bin"


@pytest.fixture
def fish(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[[str, int], None]:
  """Install an executable `fish` stand-in first on PATH; call it with its stdout and exit code.

  The collector still spawns a real subprocess, so its argument handling, exit codes and output
  parsing run for real; only the provider (and the owner's key) is out of the picture.
  """
  folder = tmp_path / "bin"
  folder.mkdir()
  monkeypatch.setenv("PATH", f"{folder}:{SYSTEM_PATH}")

  def install(stdout: str, code: int = 0) -> None:
    script = folder / "fish"
    script.write_text(f"#!/bin/sh\ncat <<'END'\n{stdout}\nEND\nexit {code}\n", encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)

  return install
