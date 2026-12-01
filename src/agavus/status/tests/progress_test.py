"""Dashboard events survive polling and legacy presence does not imply verification."""

import json
import sqlite3
from pathlib import Path

from agavus.status.progress import Activity, pipeline, record


def test_event_and_pending_migration(tmp_path: Path) -> None:
  source = tmp_path / "processed/corpus.db"
  source.parent.mkdir()
  source.touch()
  record(tmp_path, "teacher", Activity("Scored", "Gemma", 2, 3, 1))
  result = pipeline(tmp_path)
  assert result["databases"] == {
    "corpus": {"verified": False, "legacy_present": True},
    "planalto": {"verified": False, "legacy_present": False},
  }
  events = result["events"]
  assert isinstance(events, dict)
  assert events["teacher"]["accepted"] == 1
  assert not (tmp_path / "store/agathe.db").exists()


def test_pipeline_shows_scored_metadata_without_training_text(tmp_path: Path) -> None:
  store = tmp_path / "store"
  store.mkdir()
  conn = sqlite3.connect(store / "agathe.db")
  conn.executescript(
    "CREATE TABLE distillation_runs (run_id TEXT PRIMARY KEY, store_run_id INTEGER);"
    "CREATE TABLE distillation_rows (run_id TEXT, item_id TEXT, area TEXT, review_json TEXT,"
    " judge_models_json TEXT, question TEXT, answer TEXT);"
    "INSERT INTO distillation_runs VALUES ('run', 2);"
  )
  conn.execute(
    "INSERT INTO distillation_rows VALUES ('run', 'M-1', 'M', ?, ?,"
    " 'private question', 'private answer')",
    (
      json.dumps({"fluency": 5, "adequacy": 4, "supported": True, "reason": "ok"}),
      json.dumps(["claude-sonnet-4"]),
    ),
  )
  conn.commit()
  conn.close()

  result = pipeline(tmp_path)

  assert result["scored"] == [
    {"id": "M-1", "area": "M", "judge_models": ["claude-sonnet-4"], "fluency": 5, "adequacy": 4}
  ]
  assert "private question" not in str(result)
