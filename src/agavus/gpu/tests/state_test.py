"""The progress record the dashboard reads stays complete and truthful at every step."""

import json
from pathlib import Path
from typing import cast

from agavus.gpu.state import HEARTBEAT, SESSION, STAGES, Tracker, heartbeat_from, training_from

STEP, TOTAL = 120, 940


def _read(path: Path) -> dict[str, object]:
  return cast(dict[str, object], json.loads(path.read_text(encoding="utf-8")))


def _stage(document: dict[str, object], key: str) -> dict[str, object]:
  rows = cast(list[dict[str, object]], document["stages"])
  return next(row for row in rows if row["key"] == key)


def test_new_session_lists_every_stage_pending(tmp_path: Path) -> None:
  tracker = Tracker(data_dir=tmp_path, run="agathe-sft-abc-e1")
  tracker.save()
  document = _read(tmp_path / SESSION)
  assert [row["key"] for row in cast(list[dict[str, object]], document["stages"])] == [
    key for key, _ in STAGES
  ]
  assert document["state"] == "running" and document["training"] is None
  assert not list((tmp_path / SESSION).parent.glob("*.part"))


def test_stage_transitions_are_saved(tmp_path: Path) -> None:
  tracker = Tracker(data_dir=tmp_path, run="r")
  tracker.begin("gpu", "Looking for a GPU")
  assert _stage(_read(tmp_path / SESSION), "gpu")["status"] == "running"
  tracker.finish("gpu", "Reusing RTX 5090", skipped=True)
  tracker.begin("connect", "Connecting")
  tracker.fail("connect", "the training disk reported an error")
  document = _read(tmp_path / SESSION)
  assert _stage(document, "gpu")["status"] == "skipped"
  assert _stage(document, "connect")["status"] == "failed"
  assert document["state"] == "failed"
  assert document["message"] == "the training disk reported an error"


def test_training_block_comes_from_trainer_progress(tmp_path: Path) -> None:
  progress: dict[str, object] = {
    "run": "r",
    "stage": "training",
    "step": STEP,
    "total_steps": TOTAL,
    "loss": 1.2,
    "seconds_per_step": 4.7,
    "eta_seconds": 3854.0,
    "history": [{"step": 5, "loss": 2.4, "validation_loss": None}],
  }
  block = training_from(progress)
  assert block["step"] == STEP and block["validation_loss"] is None
  tracker = Tracker(data_dir=tmp_path, run="r", training=block)
  tracker.save()
  heartbeat = _read(tmp_path / HEARTBEAT)
  assert heartbeat["stage"] == "training" and heartbeat["total_steps"] == TOTAL


def test_no_heartbeat_before_the_first_step(tmp_path: Path) -> None:
  Tracker(data_dir=tmp_path, run="r").save()
  assert not (tmp_path / HEARTBEAT).exists()
  assert heartbeat_from("r", {"total_steps": None}, failed=False) is None


def test_failure_marks_the_heartbeat_failed() -> None:
  heartbeat = heartbeat_from("r", {"step": 3, "total_steps": 10, "stage": "training"}, failed=True)
  assert heartbeat is not None and heartbeat["stage"] == "failed"
