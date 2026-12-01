"""The progress record the dashboard reads stays complete and truthful at every step."""

import json
from pathlib import Path
from typing import cast

from agavus.gpu.state import LOG_LINES, LOG_TEXT, SESSION, STAGES, Tracker, training_from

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
  saved = cast(dict[str, object], _read(tmp_path / SESSION)["training"])
  assert saved["total_steps"] == TOTAL


def test_log_keeps_the_newest_lines_and_drops_repeats(tmp_path: Path) -> None:
  tracker = Tracker(data_dir=tmp_path, run="r")
  tracker.begin("gpu", "Looking for a GPU")
  tracker.say("gpu", "step 1/9")
  tracker.say("gpu", "step 1/9")
  tracker.say("mac", "x" * 1000)
  for step in range(LOG_LINES):
    tracker.say("gpu", f"line {step}")
  tracker.save()
  log = cast(list[dict[str, object]], _read(tmp_path / SESSION)["log"])
  assert len(log) == LOG_LINES
  assert log[-1]["text"] == f"line {LOG_LINES - 1}" and log[-1]["source"] == "gpu"
  assert all(len(str(row["text"])) <= LOG_TEXT for row in log)


def test_a_failure_is_logged_in_plain_words(tmp_path: Path) -> None:
  tracker = Tracker(data_dir=tmp_path, run="r")
  tracker.begin("connect", "Connecting")
  tracker.fail("connect", "the training disk reported an error")
  log = cast(list[dict[str, object]], _read(tmp_path / SESSION)["log"])
  assert [row["text"] for row in log] == [
    "Connecting",
    "Failed: the training disk reported an error",
  ]
