"""Tests for atomic, idempotent pilot-report indexing."""

import json
import sqlite3
from pathlib import Path
from typing import cast

import pytest

from agavus.store.distillation import index_report, index_student, report_id, review_passes


def report(rows: list[dict[str, object]]) -> dict[str, object]:
  """A deterministic, self-contained synthetic pilot report."""
  content: dict[str, object] = {
    "teacher": "teacher-v1",
    "judge": "judge-v2",
    "student_base": "agathe-base",
    "rubric": "cite only supported excerpts",
    "train_sha256": "a" * 64,
    "rows": rows,
  }
  return {**content, "run_id": report_id(content)}


def row(item_id: str = "legal-1") -> dict[str, object]:
  """One accepted legal answer with its full reviewer evidence."""
  return {
    "id": item_id,
    "area": "M",
    "source": "synthetic:dialogue",
    "origin_ref": "Lei 11.340/2006, art. 22",
    "license": "legislação pública",
    "question": "Quais medidas podem ser aplicadas?",
    "answer": "Art. 22. O juiz poderá aplicar medidas protetivas.",
    "review": {"fluency": 5, "adequacy": 4, "supported": True, "reason": "Trecho citado."},
    "accepted": True,
    "filter_reason": "",
  }


def write_report(path: Path, content: dict[str, object]) -> None:
  path.write_text(json.dumps(content, ensure_ascii=False, sort_keys=True), encoding="utf-8")


def rows_in(data: Path) -> list[tuple[object, ...]]:
  conn = sqlite3.connect(data / "store" / "agathe.db")
  rows = conn.execute(
    "SELECT item_id, accepted, filter_reason, review_json FROM distillation_rows ORDER BY item_id"
  ).fetchall()
  conn.close()
  return cast(list[tuple[object, ...]], rows)


def test_index_report_links_a_run_and_preserves_rejected_evidence(tmp_path: Path) -> None:
  rejected = row("filtered-2")
  rejected.update(
    {"question": "", "answer": "", "review": None, "accepted": False, "filter_reason": "private"}
  )
  duplicate = row("duplicate-3")
  duplicate.update(
    {"accepted": False, "filter_reason": "duplicate answer", "judge_models": ["claude"]}
  )
  content = report([row(), rejected, duplicate])
  path = tmp_path / "pilot.json"
  write_report(path, content)

  index_report(tmp_path / "data", path)

  run_id = str(content["run_id"])
  conn = sqlite3.connect(tmp_path / "data" / "store" / "agathe.db")
  linked = conn.execute(
    "SELECT kind, status FROM runs WHERE label=?", (f"pilot:{run_id}",)
  ).fetchone()
  conn.close()
  assert linked == ("pilot-distillation", "indexed")
  assert rows_in(tmp_path / "data") == [
    (
      "duplicate-3",
      0,
      "duplicate answer",
      json.dumps(row()["review"], ensure_ascii=False, sort_keys=True),
    ),
    ("filtered-2", 0, "private", None),
    ("legal-1", 1, "", json.dumps(row()["review"], ensure_ascii=False, sort_keys=True)),
  ]
  assert review_passes(row()["review"])


def test_reimport_is_unchanged_and_keeps_existing_store_rows(tmp_path: Path) -> None:
  data = tmp_path / "data"
  path = tmp_path / "pilot.json"
  content = report([row()])
  write_report(path, content)
  index_report(data, path)
  conn = sqlite3.connect(data / "store" / "agathe.db")
  conn.execute("INSERT INTO decisions(subject, decision) VALUES ('existing', 'preserved')")
  conn.commit()
  conn.close()

  index_report(data, path)

  assert rows_in(data) == [
    ("legal-1", 1, "", json.dumps(row()["review"], ensure_ascii=False, sort_keys=True))
  ]
  conn = sqlite3.connect(data / "store" / "agathe.db")
  assert conn.execute("SELECT decision FROM decisions WHERE subject='existing'").fetchone() == (
    "preserved",
  )
  conn.close()


def test_invalid_later_row_rolls_back_the_entire_import(tmp_path: Path) -> None:
  data = tmp_path / "data"
  path = tmp_path / "invalid.json"
  bad = row("bad-2")
  bad["review"] = {"fluency": 5, "adequacy": 5, "supported": True, "reason": ""}
  content = report([row(), bad])
  write_report(path, content)

  with pytest.raises(ValueError, match="review"):
    index_report(data, path)

  conn = sqlite3.connect(data / "store" / "agathe.db")
  assert conn.execute("SELECT COUNT(*) FROM runs").fetchone() == (0,)
  assert conn.execute("SELECT COUNT(*) FROM distillation_rows").fetchone() == (0,)
  conn.close()


def test_index_report_migrates_the_preliminary_column_order(tmp_path: Path) -> None:
  data = tmp_path / "data"
  store = data / "store"
  store.mkdir(parents=True)
  conn = sqlite3.connect(store / "agathe.db")
  conn.executescript(
    "CREATE TABLE runs (id INTEGER PRIMARY KEY, label TEXT UNIQUE NOT NULL, kind TEXT NOT NULL,"
    " started TEXT, finished TEXT, config_json TEXT, status TEXT);"
    "CREATE TABLE distillation_runs (run_id TEXT PRIMARY KEY, store_run_id INTEGER UNIQUE NOT NULL,"
    " teacher TEXT NOT NULL, judge TEXT NOT NULL, student_base TEXT NOT NULL);"
    "CREATE TABLE distillation_rows (run_id TEXT NOT NULL, item_id TEXT NOT NULL,"
    " area TEXT NOT NULL, source TEXT NOT NULL, origin_ref TEXT NOT NULL,"
    " license TEXT NOT NULL, question TEXT NOT NULL, answer TEXT NOT NULL,"
    " review_json TEXT, accepted INTEGER NOT NULL, filter_reason TEXT NOT NULL,"
    " payload_json TEXT NOT NULL, PRIMARY KEY (run_id, item_id));"
  )
  conn.close()
  path = tmp_path / "pilot.json"
  write_report(path, report([row()]))

  index_report(data, path)

  assert rows_in(data)[0][0] == "legal-1"


def test_index_student_links_checkpoint_without_replacing_other_models(tmp_path: Path) -> None:
  data = tmp_path / "data"
  path = tmp_path / "pilot.json"
  checkpoint = tmp_path / "student.safetensors"
  retrained = tmp_path / "student-retrained.safetensors"
  checkpoint.write_bytes(b"synthetic weights")
  retrained.write_bytes(b"new synthetic weights")
  content = report([row()])
  write_report(path, content)
  index_report(data, path)

  index_student(data, path, checkpoint)
  index_student(data, path, checkpoint)
  index_student(data, path, retrained)

  conn = sqlite3.connect(data / "store" / "agathe.db")
  linked = conn.execute(
    "SELECT m.base, s.checkpoint_path, s.train_sha256 FROM distillation_students s"
    " JOIN models m ON m.id=s.model_id"
  ).fetchone()
  assert linked == ("agathe-base", str(checkpoint.resolve()), "a" * 64)
  assert conn.execute("SELECT COUNT(*) FROM distillation_students").fetchone() == (2,)
  conn.close()
