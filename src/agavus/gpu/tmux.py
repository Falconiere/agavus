"""Keep the session alive when the terminal or the SSH link drops: run it inside tmux.

`python -m agavus.gpu train …` re-launches itself in the tmux session `agathe-train` and returns.
Running it again while that session still trains reuses it instead of starting a second copy.
"""

import shlex
import shutil
import subprocess
import sys
from pathlib import Path

SESSION = "agathe-train"
HERE = "--here"  # the flag the tmux copy runs with: work in this terminal, never re-launch
FINISHED = "@agathe-finished"  # session option the command sets when it ends


def _tmux(*arguments: str) -> subprocess.CompletedProcess[str]:
  return subprocess.run(["tmux", *arguments], capture_output=True, text=True, check=False)


def busy(session: str) -> bool:
  """Whether the session exists and has not marked itself finished (see `command`)."""
  if _tmux("has-session", "-t", f"={session}").returncode != 0:
    return False
  return not _tmux("show-options", "-qv", "-t", f"={session}:", FINISHED).stdout.strip()


def command(argv: list[str], root: Path) -> str:
  """The shell line tmux runs: this CLI with --here, then mark the session finished."""
  line = shlex.join(["uv", "run", "python", "-m", "agavus.gpu", *argv, HERE])
  mark = f"tmux set-option -t ={SESSION}: {FINISHED} 1"
  done = 'echo; echo "Session finished (exit $code). This window stays open; Ctrl-d closes it."'
  return f"cd {shlex.quote(str(root))} && {line}; code=$?; {mark}; {done}; exec $SHELL"


def launch(argv: list[str], root: Path) -> int:
  """Start (or reuse) the tmux session; returns at once with how to watch it."""
  if shutil.which("tmux") is None:
    print("tmux is not installed: running in this terminal instead", file=sys.stderr)
    return -1
  if busy(SESSION):
    print(f"Already running in tmux session '{SESSION}'. Watch: tmux attach -t {SESSION}")
    return 0
  _tmux("kill-session", "-t", f"={SESSION}")  # an old, finished session
  # sh -c: the line is POSIX, whatever the login shell (fish here) is.
  started = _tmux("new-session", "-d", "-s", SESSION, "sh", "-c", command(argv, root))
  if started.returncode != 0:
    print(f"could not start tmux: {started.stderr.strip()}", file=sys.stderr)
    return 1
  print(f"Started in tmux session '{SESSION}'; it keeps running if this terminal closes.")
  print(f"Watch: tmux attach -t {SESSION}   (detach: Ctrl-b then d)")
  print("Dashboard: uv run python -m agavus.status   (http://127.0.0.1:7863)")
  return 0
