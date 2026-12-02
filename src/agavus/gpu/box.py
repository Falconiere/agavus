"""SSH to the rented machine: run a command, push a file, read a file. Argument lists only."""

import hashlib
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

KEY = Path.home() / ".ssh" / "gpu_macmini"
MAX_PORT = 65535
_HOST = re.compile(r"[A-Za-z0-9][A-Za-z0-9.-]{0,252}")
_USER = re.compile(r"[a-z_][a-z0-9_-]{0,31}")
_OPTIONS = (
  "-o",
  "IdentitiesOnly=yes",
  "-o",
  "BatchMode=yes",
  "-o",
  "StrictHostKeyChecking=accept-new",
  "-o",
  "ConnectTimeout=20",
  "-o",
  "ServerAliveInterval=30",
  "-o",
  "LogLevel=ERROR",
)


class BoxError(Exception):
  """A remote command failed; carries the exit code and the last lines of its output."""


@dataclass(frozen=True)
class Box:
  """A validated SSH address; built only through `box_at`."""

  host: str
  port: int
  user: str

  def _command(self, remote: str) -> list[str]:
    address = f"{self.user}@{self.host}"
    return ["ssh", "-i", str(KEY), *_OPTIONS, "-p", str(self.port), address, remote]

  def run(self, remote: str, *, timeout: float = 120, stdin: bytes | None = None) -> str:
    """Run one remote shell command and return its stdout; any failure raises BoxError."""
    try:
      done = subprocess.run(
        self._command(remote), input=stdin, capture_output=True, timeout=timeout, check=False
      )
    except subprocess.TimeoutExpired as error:  # a slow or dropped link is a failure like any other
      raise BoxError(f"remote command timed out after {timeout:g} s") from error
    if done.returncode != 0:
      tail = (done.stderr or done.stdout).decode("utf-8", "replace").strip().splitlines()[-3:]
      raise BoxError(f"remote command failed (exit {done.returncode}): {' | '.join(tail)}")
    return done.stdout.decode("utf-8", "replace")

  def push(self, local: Path, remote: str) -> None:
    """Copy a small file atomically: write beside the target, then rename over it."""
    folder = remote.rsplit("/", 1)[0]
    self.run(
      f"mkdir -p '{folder}' && cat > '{remote}.part' && mv '{remote}.part' '{remote}'",
      stdin=local.read_bytes(),
      timeout=600,
    )

  def sha256(self, remote: str) -> str:
    """Hex SHA-256 of a remote file, or '' when it does not exist."""
    out = self.run(f"test -f '{remote}' && sha256sum '{remote}' || true", timeout=900)
    return out.split(" ", 1)[0].strip()

  def log(self, line: str) -> None:
    """Append one line to the session log the status dashboard tails."""
    safe = line.replace("'", "")
    self.run(f"echo '{safe}' >> /workspace/local/session.log")


def box_at(host: str, port: int, user: str) -> Box:
  """Validate an address from the provider before it reaches ssh's arguments."""
  if not (_HOST.fullmatch(host) and _USER.fullmatch(user) and 0 < port <= MAX_PORT):
    raise BoxError("the machine has no usable SSH address yet")
  return Box(host=host, port=port, user=user)


def sha256(path: Path) -> str:
  """Hex SHA-256 of a local file, streamed."""
  digest = hashlib.sha256()
  with path.open("rb") as handle:
    for block in iter(lambda: handle.read(1 << 20), b""):
      digest.update(block)
  return digest.hexdigest()
