"""Read-only, atomic index of self-contained pilot-distillation reports."""

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import cast

from agavus.store import registry

REPORT_FIELDS = {"teacher", "judge", "student_base", "run_id", "rows"}
ROW_FIELDS = {
  "id",
  "area",
  "source",
  "origin_ref",
  "license",
  "question",
  "answer",
  "review",
  "accepted",
  "filter_reason",
}
REVIEW_FIELDS = {"fluency", "adequacy", "supported", "reason"}
RUN_KIND = "pilot-distillation"
MAX_SCORE = 5
MIN_ACCEPTED_SCORE = 4


def _object(value: object, label: str) -> dict[str, object]:
  if not isinstance(value, dict):
    raise ValueError(f"{label} must be an object")
  return cast(dict[str, object], value)


def _text(value: object, label: str, *, empty: bool = False) -> str:
  if not isinstance(value, str) or (not empty and not value.strip()):
    raise ValueError(f"{label} must be a nonempty string")
  return value


def _review(value: object) -> dict[str, object] | None:
  if value is None:
    return None
  review = _object(value, "review")
  scores = (review.get("fluency"), review.get("adequacy"))
  if (
    set(review) != REVIEW_FIELDS
    or any(type(score) is not int or not 1 <= score <= MAX_SCORE for score in scores)
    or type(review.get("supported")) is not bool
    or not isinstance(review.get("reason"), str)
    or not str(review["reason"]).strip()
  ):
    raise ValueError("review schema is invalid")
  return review


def review_passes(value: object) -> bool:
  """Require a complete review before sharing its acceptance decision."""
  review = _review(value)
  if review is None:
    raise ValueError("review is required")
  return (
    bool(review["supported"])
    and min(cast(int, review["fluency"]), cast(int, review["adequacy"])) >= MIN_ACCEPTED_SCORE
  )


def _canonical(value: object) -> str:
  return json.dumps(value, ensure_ascii=False, sort_keys=True)


def report_id(content: dict[str, object]) -> str:
  """The stable identifier used by pilot reports before their run_id is added."""
  return hashlib.sha256(_canonical(content).encode()).hexdigest()


def _row(value: object) -> dict[str, object]:
  row = _object(value, "row")
  if not set(row) >= ROW_FIELDS:
    raise ValueError("row schema is invalid")
  for field in ROW_FIELDS - {"review", "accepted", "filter_reason", "question", "answer"}:
    _text(row[field], field)
  if type(row["accepted"]) is not bool:
    raise ValueError("accepted must be a boolean")
  if not isinstance(row["filter_reason"], str):
    raise ValueError("filter_reason must be a string")
  review = _review(row["review"])
  if review is None and (row["accepted"] or not row["filter_reason"].strip()):
    raise ValueError("filtered rows need a reason")
  if review is not None:
    _text(row["question"], "question")
    _text(row["answer"], "answer")
  elif not isinstance(row["question"], str) or not isinstance(row["answer"], str):
    raise ValueError("filtered text must be strings")
  models = row.get("judge_models", [])
  if not isinstance(models, list) or any(
    not isinstance(model, str) or not model for model in models
  ):
    raise ValueError("judge_models must be strings")
  return row


def _report(path: Path) -> dict[str, object]:
  loaded = _object(json.loads(path.read_text(encoding="utf-8")), "report")
  if not set(loaded) >= REPORT_FIELDS:
    raise ValueError("report schema is invalid")
  for field in REPORT_FIELDS - {"rows"}:
    _text(loaded[field], field)
  content = {key: value for key, value in loaded.items() if key != "run_id"}
  if str(loaded["run_id"]) != report_id(content):
    raise ValueError("run_id does not match report content")
  if not isinstance(loaded["rows"], list):
    raise ValueError("rows must be a list")
  rows = [_row(row) for row in loaded["rows"]]
  if len({str(row["id"]) for row in rows}) != len(rows):
    raise ValueError("row ids must be unique")
  return {**loaded, "rows": rows}


def _run(conn: sqlite3.Connection, report: dict[str, object]) -> None:
  run_id = str(report["run_id"])
  label = f"pilot:{run_id}"
  found = conn.execute("SELECT id, kind FROM runs WHERE label=?", (label,)).fetchone()
  if found is not None and found[1] != RUN_KIND:
    raise ValueError("run label collision")
  if found is None:
    config = {key: report[key] for key in REPORT_FIELDS - {"rows", "run_id"}}
    conn.execute(
      "INSERT INTO runs(label, kind, config_json, status) VALUES (?,?,?,?)",
      (label, RUN_KIND, _canonical(config), "indexed"),
    )
    found = conn.execute("SELECT id, kind FROM runs WHERE label=?", (label,)).fetchone()
  assert found is not None
  identity = (report["teacher"], report["judge"], report["student_base"])
  stored = conn.execute(
    "SELECT teacher, judge, student_base FROM distillation_runs WHERE run_id=?", (run_id,)
  ).fetchone()
  if stored is not None and stored != identity:
    raise ValueError("distillation run collision")
  extras = {key: value for key, value in report.items() if key not in REPORT_FIELDS}
  conn.execute(
    "INSERT OR IGNORE INTO distillation_runs VALUES (?,?,?,?,?,?,?)",
    (run_id, found[0], *identity, report.get("rubric"), _canonical(extras)),
  )


def _rows(conn: sqlite3.Connection, report: dict[str, object]) -> None:
  run_id = str(report["run_id"])
  for row in cast(list[dict[str, object]], report["rows"]):
    payload = _canonical(row)
    found = conn.execute(
      "SELECT payload_json FROM distillation_rows WHERE run_id=? AND item_id=?", (run_id, row["id"])
    ).fetchone()
    if found is not None:
      if found[0] != payload:
        raise ValueError("distillation row collision")
      continue
    review = _review(row["review"])
    extras = {key: value for key, value in row.items() if key not in ROW_FIELDS | {"judge_models"}}
    conn.execute(
      "INSERT INTO distillation_rows(run_id, item_id, area, source, origin_ref, license, question,"
      " answer, review_json, accepted, filter_reason, judge_models_json, extras_json, payload_json)"
      " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
      (
        run_id,
        row["id"],
        row["area"],
        row["source"],
        row["origin_ref"],
        row["license"],
        row["question"],
        row["answer"],
        None if review is None else _canonical(review),
        int(cast(bool, row["accepted"])),
        row["filter_reason"],
        _canonical(row.get("judge_models", [])),
        _canonical(extras),
        payload,
      ),
    )


def _file_hash(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as file:
    while chunk := file.read(1024 * 1024):
      digest.update(chunk)
  return digest.hexdigest()


def _student(conn: sqlite3.Connection, report: dict[str, object], checkpoint: Path) -> None:
  run_id = str(report["run_id"])
  train_sha256 = _text(report.get("train_sha256"), "train_sha256")
  found = conn.execute(
    "SELECT store_run_id FROM distillation_runs WHERE run_id=?", (run_id,)
  ).fetchone()
  if found is None:
    raise ValueError("distillation report is not indexed")
  weights_sha256 = _file_hash(checkpoint)
  model_id = f"student:{weights_sha256}"
  path = str(checkpoint.resolve())
  existing = conn.execute(
    "SELECT model_id, checkpoint_path, weights_sha256, train_sha256 FROM distillation_students"
    " WHERE run_id=? AND model_id=?",
    (run_id, model_id),
  ).fetchone()
  identity = (model_id, path, weights_sha256, train_sha256)
  if existing is not None and existing != identity:
    raise ValueError("student checkpoint collision")
  conn.execute(
    "INSERT OR IGNORE INTO models(id, name, base, source, access, license, notes)"
    " VALUES (?,?,?,?,?,?,?)",
    (model_id, model_id, report["student_base"], path, "local", None, "pilot distillation"),
  )
  conn.execute("INSERT OR IGNORE INTO run_models VALUES (?,?)", (found[0], model_id))
  conn.execute(
    "INSERT OR IGNORE INTO distillation_students VALUES (?,?,?,?,?)",
    (run_id, model_id, path, weights_sha256, train_sha256),
  )


def index_report(data: Path, report: Path) -> None:
  """Index one report without changing it; repeated matching imports are no-ops."""
  conn = registry.connect(data)
  try:
    parsed = _report(report)
    with conn:
      _run(conn, parsed)
      _rows(conn, parsed)
  finally:
    conn.close()


def index_student(data_dir: Path, report: Path, checkpoint: Path) -> None:
  """Link one immutable student checkpoint to an already indexed pilot report."""
  conn = registry.connect(data_dir)
  try:
    parsed = _report(report)
    with conn:
      _student(conn, parsed, checkpoint)
  finally:
    conn.close()
