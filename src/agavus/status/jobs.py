"""Background jobs shown beside the training session (embedding, imports, GPU batches).

Each job publishes one record, `<data_dir>/lab/jobs/<key>.json`, written atomically: a job on
this Mac writes its own, a job on a rented GPU is mirrored by a watcher on this Mac. The
dashboard reads every record, validates it like the session file and skips a damaged one.
A finished record can be archived from the page: it moves to `lab/jobs/archive/`, never deleted.
"""

import json
import os
import re
import time
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from agavus.gpu.state import now, write_json
from agavus.status.session import (
  _choice,
  _count,
  _InvalidSessionError,
  _mapping,
  _number,
  _stamp,
  _text,
)

JOBS = Path("lab/jobs")
ARCHIVE = JOBS / "archive"
KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}")  # a record's file name, nothing that walks
PLACES = ("mac", "gpu")
JOB_STATES = ("running", "complete", "failed")
MIN_MINUTES = 0.1  # before this, a rate is noise
WINDOW_SECONDS = 300  # the rate follows the last five minutes, not the whole run
STALE_SECONDS = 180


@dataclass(frozen=True)
class Job:
  """What one job tells the dashboard; `help` says in plain words what it does and why."""

  key: str
  title: str
  help: str
  where: str
  unit: str
  done: int
  total: int
  state: str = "running"
  detail: str = ""
  rate_per_minute: float | None = None
  cost_brl: float | None = None
  stale_after: int = STALE_SECONDS  # seconds without an update before the page warns


@dataclass
class Meter:
  """Publishes a job's progress with its rate over the last `window` seconds."""

  data_dir: Path
  job: Job
  started_at: str = field(default_factory=now)
  window: float = WINDOW_SECONDS
  _seen: deque[tuple[float, int]] = field(default_factory=deque)

  def update(
    self,
    done: int,
    *,
    state: str = "running",
    detail: str | None = None,
    cost_brl: float | None = None,
  ) -> None:
    """Save the job with `done` items finished (and its state, detail and cost when given)."""
    clock = time.monotonic()
    self._seen.append((clock, done))
    while clock - self._seen[0][0] > self.window:
      self._seen.popleft()
    minutes = (clock - self._seen[0][0]) / 60
    rate = (done - self._seen[0][1]) / minutes if minutes > MIN_MINUTES else None
    self.job = replace(
      self.job,
      done=done,
      state=state,
      detail=self.job.detail if detail is None else detail,
      cost_brl=self.job.cost_brl if cost_brl is None else cost_brl,
      rate_per_minute=rate,
    )
    record = asdict(self.job) | {"started_at": self.started_at, "updated_at": now()}
    write_json(self.data_dir / JOBS / f"{self.job.key}.json", record)


def _job(values: dict[str, object]) -> dict[str, object]:
  done, total = _count(values.get("done"), "done"), _count(values.get("total"), "total")
  return {
    "key": _text(values.get("key"), "key"),
    "title": _text(values.get("title"), "title"),
    "help": _text(values.get("help"), "help"),
    "where": _choice(values.get("where"), "where", PLACES),
    "unit": _text(values.get("unit"), "unit"),
    "state": _choice(values.get("state"), "state", JOB_STATES),
    "done": min(done, total),
    "total": total,
    "detail": _text(values.get("detail"), "detail"),
    "rate_per_minute": _number(values.get("rate_per_minute"), "rate_per_minute"),
    "cost_brl": _number(values.get("cost_brl"), "cost_brl"),
    "started_at": _stamp(values.get("started_at"), "started_at"),
    "updated_at": _stamp(values.get("updated_at"), "updated_at"),
    "stale_after": _count(values.get("stale_after", STALE_SECONDS), "stale_after"),
  }


def jobs(data: Path) -> list[dict[str, object]]:
  """Every readable job record, running ones first, then newest start first; a damaged record
  is left out."""
  found: list[dict[str, object]] = []
  for path in sorted((data / JOBS).glob("*.json")):
    try:
      found.append(_job(_mapping(json.loads(path.read_text(encoding="utf-8")), "job")))
    except (OSError, ValueError, RecursionError, _InvalidSessionError):
      continue
  found.sort(key=lambda job: str(job["started_at"]), reverse=True)
  return sorted(found, key=lambda job: job["state"] != "running")


def archive(data: Path, key: str | None = None) -> list[str]:
  """Move the finished record `key` (or every finished one) to the archive; return their keys.

  Running, missing, damaged or oddly named records stay put: archiving never stops a job.
  """
  folder = data / JOBS
  names = [key] if key is not None else [path.stem for path in sorted(folder.glob("*.json"))]
  moved: list[str] = []
  for name in names:
    path = folder / f"{name}.json"
    if not KEY.fullmatch(name) or not path.is_file():
      continue
    try:
      record = _job(_mapping(json.loads(path.read_text(encoding="utf-8")), "job"))
    except (OSError, ValueError, RecursionError, _InvalidSessionError):
      continue
    if record["state"] == "running":
      continue
    target = data / ARCHIVE / f"{name}-{now().replace(':', '')}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    os.replace(path, target)
    moved.append(name)
  return moved
