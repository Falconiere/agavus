"""Storage-location checks for dialogue journals."""

import sqlite3
from pathlib import Path

import pytest

from agavus.model.dialogues.journal import Journal
from agavus.store import journals


def legacy(folder: Path, rows: list[tuple[str, str]]) -> Path:
  folder.mkdir(parents=True, exist_ok=True)
  path = folder / "dialogues.sqlite"
  with sqlite3.connect(path) as conn:
    conn.execute("CREATE TABLE records (id TEXT PRIMARY KEY, value TEXT NOT NULL)")
    conn.executemany("INSERT INTO records VALUES (?,?)", rows)
  return path


def test_lab_dialogue_journal_uses_the_unified_store(tmp_path: Path) -> None:
  folder = tmp_path / "data" / "lab" / "dialogues" / "dev" / "run"
  journal = Journal(folder)

  journal.freeze("manifest", {"suite_sha256": "abc"})
  assert journal.get("manifest") == '{"suite_sha256": "abc"}'
  assert not (folder / "dialogues.sqlite").exists()
  with sqlite3.connect(tmp_path / "data" / "store" / "agathe.db") as conn:
    row = conn.execute("SELECT namespace,id,value FROM journal_records").fetchone()
  assert row == ("dev/run", "manifest", '{"suite_sha256": "abc"}')
  with pytest.raises(ValueError, match="frozen manifest"):
    journal.freeze("manifest", {"suite_sha256": "changed"})


def test_legacy_journal_requires_a_matching_migration(tmp_path: Path) -> None:
  data = tmp_path / "data"
  folder = data / "lab" / "dialogues" / "dev" / "run"
  source = legacy(folder, [("manifest", "first")])

  with pytest.raises(ValueError, match="migrate"):
    Journal(folder)
  journals.migrate(data)
  assert Journal(folder).get("manifest") == "first"
  with sqlite3.connect(data / "store" / "agathe.db") as conn:
    conn.execute("DELETE FROM journal_records WHERE namespace='dev/run'")
  with pytest.raises(ValueError, match="unified journal differs"):
    Journal(folder)
  journals.migrate(data)
  with sqlite3.connect(source) as conn:
    conn.execute("INSERT INTO records VALUES ('late', 'unmigrated')")
  with pytest.raises(ValueError, match="changed after migration"):
    Journal(folder)


def test_revision_journal_stays_in_its_frozen_local_database(tmp_path: Path) -> None:
  folder = tmp_path / "data" / "lab" / "dialogues" / "revisions" / "probe"
  journal = Journal(folder)

  journal.store("manifest", "historical")
  assert journal.get("manifest") == "historical"
  assert (folder / "dialogues.sqlite").is_file()
  assert not (tmp_path / "data" / "store" / "agathe.db").exists()
