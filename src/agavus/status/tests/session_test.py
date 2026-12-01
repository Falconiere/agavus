"""The GPU training-session snapshot is validated strictly and never raises."""

import json
from pathlib import Path
from typing import cast

import pytest

from agavus.status.session import (
  HISTORY_LIMIT,
  LOG_LIMIT,
  NO_SESSION,
  SESSION,
  STAGE_KEYS,
  TEXT_LIMIT,
  session,
)

STAGE = {
  "key": "preflight",
  "title": "Check local data",
  "status": "done",
  "detail": "7,719 rows, sha256 03c1ee7d",
  "started_at": "2026-12-01T14:50:00Z",
  "finished_at": "2026-12-01T14:51:00Z",
}
TRAINING = {
  "step": 120,
  "total_steps": 965,
  "epoch": 0.12,
  "loss": 1.23,
  "validation_loss": None,
  "learning_rate": 0.0001,
  "seconds_per_step": 4.1,
  "eta_seconds": 3460,
  "history": [{"step": 10, "loss": 2.1, "validation_loss": None}],
}
LOG = [
  {"at": "2026-12-01T18:23:31Z", "source": "mac", "text": "Training: step 12 of 12"},
  {"at": "2026-12-01T18:23:35Z", "source": "gpu", "text": "step 12/12 · loss 2.238 · lr 9.0e-05"},
]
LOG_CONTRACT = 300  # docs/status.md: at most 300 lines, oldest first
DOCUMENT: dict[str, object] = {
  "run": "gemma4-sft-20261201-1500",
  "updated_at": "2026-12-01T15:00:00Z",
  "state": "running",
  "stage": "train",
  "message": "Training: step 120 of 965",
  "stages": [STAGE, {**STAGE, "key": "gpu", "title": "Rent a GPU", "status": "running"}],
  "gpu": {
    "gpu_key": "economic_RTX_5090@NA",
    "label": "RTX 5090 · América do Norte",
    "price_per_hour_brl": 9.75,
    "instance_status": "running",
    "host": "10.0.0.7",
    "disk_token": "secret",
  },
  "cost": {"charged_brl": 19.27, "hours": 0.33},
  "training": TRAINING,
  "log": LOG,
}


def write_session(data: Path, document: object) -> None:
  path = data / SESSION
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(json.dumps(document), encoding="utf-8")


def _ready(data: Path) -> dict[str, object]:
  result = session(data)
  assert result["state"] == "ready", result
  return cast(dict[str, object], result["session"])


def test_valid_session_is_normalized_to_all_nine_stages(tmp_path: Path) -> None:
  write_session(tmp_path, DOCUMENT)

  result = _ready(tmp_path)

  stages = cast(list[dict[str, object]], result["stages"])
  assert [stage["key"] for stage in stages] == list(STAGE_KEYS)
  assert stages[0] == {**STAGE, "help": stages[0]["help"]}
  assert stages[1]["status"] == "running"
  assert all(stage["status"] == "pending" and stage["title"] for stage in stages[2:])
  assert all(stage["help"] for stage in stages)
  assert result["state"] == "running"
  assert result["stage"] == "train"
  assert result["training"] == TRAINING


def test_gpu_keeps_only_the_display_allowlist(tmp_path: Path) -> None:
  write_session(tmp_path, DOCUMENT)

  result = _ready(tmp_path)

  assert result["gpu"] == {
    "label": "RTX 5090 · América do Norte",
    "price_per_hour_brl": 9.75,
    "instance_status": "running",
  }
  assert "10.0.0.7" not in json.dumps(result)
  assert "secret" not in json.dumps(result)


def test_optional_sections_may_be_null_or_absent(tmp_path: Path) -> None:
  early = {key: value for key, value in DOCUMENT.items() if key not in {"gpu", "cost", "training"}}
  early["stages"] = []
  write_session(tmp_path, early)

  result = _ready(tmp_path)

  assert result["gpu"] is None
  assert result["training"] is None
  assert result["cost"] == {"charged_brl": None, "hours": None}
  stages = cast(list[dict[str, object]], result["stages"])
  assert [stage["status"] for stage in stages] == ["pending"] * len(STAGE_KEYS)


def test_missing_file_is_a_friendly_empty_state(tmp_path: Path) -> None:
  assert session(tmp_path) == {"state": "empty", "reason": NO_SESSION}


@pytest.mark.parametrize(
  "raw",
  [b"{not json", b"[]", b'"text"', b"null", b"\xff\xfe\x00", b"[" * 100_000, b""],
)
def test_corrupt_file_is_an_invalid_state_not_an_exception(tmp_path: Path, raw: bytes) -> None:
  path = tmp_path / SESSION
  path.parent.mkdir(parents=True)
  path.write_bytes(raw)

  result = session(tmp_path)

  assert result["state"] == "invalid"
  assert isinstance(result["reason"], str)
  assert "session" not in result


@pytest.mark.parametrize(
  "override",
  [
    {"run": 7},
    {"state": "paused"},
    {"state": None},
    {"stage": "launch"},
    {"message": ["not", "text"]},
    {"updated_at": "yesterday"},
    {"updated_at": 1_764_600_000},
    {"stages": "preflight"},
    {"stages": ["preflight"]},
    {"stages": [{"key": "launch", "status": "done"}]},
    {"stages": [{"key": "gpu", "status": "almost"}]},
    {"stages": [{"key": "gpu"}]},
    {"stages": [{"key": "gpu", "status": "done", "started_at": "soon"}]},
    {"stages": [{"key": "gpu", "status": "done"}, {"key": "gpu", "status": "done"}]},
    {"stages": [{"key": "train", "status": "done"}, {"key": "gpu", "status": "done"}]},
    {"gpu": "RTX"},
    {"gpu": {"price_per_hour_brl": True}},
    {"cost": {"charged_brl": "19.27"}},
    {"cost": {"hours": -1}},
    {"training": [1, 2]},
    {"training": {**TRAINING, "step": True}},
    {"training": {**TRAINING, "step": 1.5}},
    {"training": {**TRAINING, "step": 966}},
    {"training": {**TRAINING, "total_steps": None}},
    {"training": {**TRAINING, "loss": False}},
    {"training": {**TRAINING, "loss": "1.2"}},
    {"training": {**TRAINING, "eta_seconds": -3}},
    {"training": {**TRAINING, "learning_rate": 10**400}},
    {"training": {**TRAINING, "history": {"step": 1}}},
    {"training": {**TRAINING, "history": [{"step": 1, "loss": True}]}},
    {"training": {**TRAINING, "history": [{"loss": 1.0}]}},
    {"log": "Training: step 12"},
    {"log": {"at": "2026-12-01T18:23:31Z", "source": "mac", "text": "x"}},
    {"log": ["Training: step 12"]},
    {"log": [{**LOG[0], "source": "box"}]},
    {"log": [{**LOG[0], "source": None}]},
    {"log": [{**LOG[0], "source": "MAC"}]},
    {"log": [{**LOG[0], "at": "last night"}]},
    {"log": [{**LOG[0], "at": 1_764_600_000}]},
    {"log": [{**LOG[0], "at": None}]},
    {"log": [{**LOG[0], "text": 12}]},
    {"log": [{"source": "mac", "text": "no time"}]},
    {"log": [LOG[0], {"at": "2026-12-01T18:23:35Z", "source": "gpu"}]},
  ],
)
def test_invalid_field_makes_the_session_invalid(
  tmp_path: Path, override: dict[str, object]
) -> None:
  write_session(tmp_path, {**DOCUMENT, **override})

  result = session(tmp_path)

  assert result["state"] == "invalid"
  assert str(result["reason"]).startswith("The session file is not valid: ")


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_numbers_are_rejected(tmp_path: Path, literal: str) -> None:
  path = tmp_path / SESSION
  path.parent.mkdir(parents=True)
  text = json.dumps(DOCUMENT).replace('"loss": 1.23', f'"loss": {literal}')
  assert literal in text
  path.write_text(text, encoding="utf-8")

  assert session(tmp_path)["state"] == "invalid"


def test_invalid_reason_never_echoes_the_offending_value(tmp_path: Path) -> None:
  write_session(tmp_path, {**DOCUMENT, "state": "disk_token=abc123"})

  assert "abc123" not in json.dumps(session(tmp_path))


def test_free_text_is_capped_and_history_is_sorted_and_trimmed(tmp_path: Path) -> None:
  history = [
    {"step": step, "loss": 1.0, "validation_loss": None}
    for step in reversed(range(HISTORY_LIMIT + 5))
  ]
  document = {
    **DOCUMENT,
    "message": "x" * (TEXT_LIMIT * 3),
    "training": {**TRAINING, "history": history},
  }
  write_session(tmp_path, document)

  result = _ready(tmp_path)

  assert result["message"] == "x" * TEXT_LIMIT
  points = cast(list[dict[str, object]], cast(dict[str, object], result["training"])["history"])
  # The file lists steps newest first; the reader keeps its last HISTORY_LIMIT entries, ascending.
  assert [point["step"] for point in points] == list(range(HISTORY_LIMIT))


def test_session_is_replaced_atomically_between_polls(tmp_path: Path) -> None:
  write_session(tmp_path, DOCUMENT)
  assert _ready(tmp_path)["state"] == "running"

  path = tmp_path / SESSION
  replacement = path.with_name("session.json.tmp")
  replacement.write_text(json.dumps({**DOCUMENT, "state": "complete"}), encoding="utf-8")
  replacement.replace(path)

  assert _ready(tmp_path)["state"] == "complete"


def test_log_is_kept_in_order_with_its_source_and_time(tmp_path: Path) -> None:
  write_session(tmp_path, DOCUMENT)

  assert _ready(tmp_path)["log"] == LOG


@pytest.mark.parametrize("missing", ["absent", "null", "empty"])
def test_missing_or_empty_log_is_an_empty_list(tmp_path: Path, missing: str) -> None:
  document = {key: value for key, value in DOCUMENT.items() if key != "log"}
  if missing != "absent":
    document["log"] = None if missing == "null" else []
  write_session(tmp_path, document)

  assert _ready(tmp_path)["log"] == []


def test_long_log_text_is_truncated_not_rejected(tmp_path: Path) -> None:
  write_session(tmp_path, {**DOCUMENT, "log": [{**LOG[0], "text": "y" * (TEXT_LIMIT + 50)}]})

  (line,) = cast(list[dict[str, object]], _ready(tmp_path)["log"])

  assert line["text"] == "y" * TEXT_LIMIT


def test_only_the_newest_log_lines_are_kept(tmp_path: Path) -> None:
  lines = [{**LOG[0], "text": f"line {number}"} for number in range(LOG_LIMIT + 25)]
  write_session(tmp_path, {**DOCUMENT, "log": lines})

  kept = cast(list[dict[str, object]], _ready(tmp_path)["log"])

  assert LOG_LIMIT == LOG_CONTRACT
  assert [line["text"] for line in kept] == [f"line {n}" for n in range(25, LOG_LIMIT + 25)]


def test_log_text_stays_text_and_never_leaks_into_the_reason(tmp_path: Path) -> None:
  markup = "<img src=x onerror=alert(1)> disk_token=abc123"
  write_session(tmp_path, {**DOCUMENT, "log": [{**LOG[0], "text": markup}]})
  assert cast(list[dict[str, object]], _ready(tmp_path)["log"])[0]["text"] == markup

  write_session(tmp_path, {**DOCUMENT, "log": [{**LOG[0], "source": markup}]})
  result = session(tmp_path)
  assert result["state"] == "invalid"
  assert "abc123" not in json.dumps(result)
