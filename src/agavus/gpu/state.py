"""The session's progress record: `<data_dir>/lab/gpu-session/session.json` (docs/status.md).

Written atomically after every change so the dashboard can poll it every second. The same
numbers are mirrored into the older `lab/depth-pilot/training.json` heartbeat.
"""

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

SESSION = Path("lab/gpu-session/session.json")
HEARTBEAT = Path("lab/depth-pilot/training.json")
# (key, title) in run order; the dashboard explains each key in plain language.
STAGES: tuple[tuple[str, str], ...] = (
  ("preflight", "Check the training data on this Mac"),
  ("gpu", "Rent a GPU"),
  ("connect", "Connect and wait for the training disk"),
  ("upload", "Upload the training script and data"),
  ("setup", "Install the training software"),
  ("weights", "Download Gemma 4"),
  ("train", "Train Agathe"),
  ("fetch", "Save the adapter to the training disk"),
  ("finish", "Finish and report the cost"),
)
_HEARTBEAT_STAGES = {"training", "evaluating", "complete", "failed"}
type Json = dict[str, object]


def now() -> str:
  return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_json(path: Path, document: Json) -> None:
  """Replace a file atomically so a reader never sees a partial write."""
  path.parent.mkdir(parents=True, exist_ok=True)
  part = path.with_suffix(".part")
  part.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
  os.replace(part, path)


@dataclass
class Tracker:
  """Mutable progress of one session; every change is saved at once."""

  data_dir: Path
  run: str
  state: str = "running"
  stage: str = "preflight"
  message: str = "Starting"
  gpu: Json | None = None
  cost: Json = field(default_factory=lambda: {"charged_brl": None, "hours": None})
  training: Json | None = None
  stages: list[Json] = field(default_factory=list)
  started: float = field(default_factory=time.monotonic)

  def __post_init__(self) -> None:
    self.stages = [
      {
        "key": key,
        "title": title,
        "status": "pending",
        "detail": "",
        "started_at": None,
        "finished_at": None,
      }
      for key, title in STAGES
    ]

  def _row(self, key: str) -> Json:
    return next(row for row in self.stages if row["key"] == key)

  def begin(self, key: str, message: str) -> None:
    self.stage, self.message = key, message
    self._row(key).update(status="running", started_at=now())
    self.save()

  def note(self, message: str) -> None:
    self.message = message
    self._row(self.stage)["detail"] = message
    self.save()

  def finish(self, key: str, detail: str, *, skipped: bool = False) -> None:
    self._row(key).update(status="skipped" if skipped else "done", detail=detail, finished_at=now())
    self.message = detail
    self.save()

  def fail(self, key: str, reason: str) -> None:
    self.state, self.message = "failed", reason
    self._row(key).update(status="failed", detail=reason, finished_at=now())
    self.save()

  def complete(self, message: str) -> None:
    self.state, self.message = "complete", message
    self.save()

  def document(self) -> Json:
    return {
      "run": self.run,
      "updated_at": now(),
      "state": self.state,
      "stage": self.stage,
      "message": self.message,
      "stages": self.stages,
      "gpu": self.gpu,
      "cost": self.cost,
      "training": self.training,
    }

  def save(self) -> None:
    write_json(self.data_dir / SESSION, self.document())
    heartbeat = heartbeat_from(self.run, self.training, failed=self.state == "failed")
    if heartbeat is not None:
      write_json(self.data_dir / HEARTBEAT, heartbeat)


def training_from(progress: Json) -> Json:
  """The dashboard's training block from the trainer's progress.json (unknown values stay None)."""
  keys = (
    "step",
    "total_steps",
    "epoch",
    "loss",
    "validation_loss",
    "learning_rate",
    "seconds_per_step",
    "eta_seconds",
    "history",
  )
  block: Json = {key: progress.get(key) for key in keys}
  block["stage"] = progress.get("stage")
  return block


def heartbeat_from(run: str, training: Json | None, *, failed: bool) -> Json | None:
  """The older heartbeat format, only once the trainer has reported a step."""
  if training is None or not isinstance(training.get("total_steps"), int):
    return None
  stage = "failed" if failed else str(training.get("stage") or "training")
  return {
    "run": run,
    "stage": stage if stage in _HEARTBEAT_STAGES else "training",
    "step": training.get("step"),
    "total_steps": training.get("total_steps"),
    "seconds_per_step": training.get("seconds_per_step"),
    "validation_loss": training.get("validation_loss"),
    "updated_at": now(),
  }
