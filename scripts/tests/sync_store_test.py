"""Verify a unified-store backup survives a live SQLite writer."""

import hashlib
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from sync_store import sqlite_snapshot


def test_snapshot_contains_only_committed_rows_from_wal(tmp_path: Path) -> None:
  source = tmp_path / "live.db"
  target = tmp_path / "backup.db"
  with closing(sqlite3.connect(source)) as writer:
    writer.execute("PRAGMA journal_mode=WAL")
    writer.execute("CREATE TABLE events(value TEXT)")
    writer.execute("INSERT INTO events VALUES ('committed')")
    writer.commit()
    writer.execute("INSERT INTO events VALUES ('pending')")
    source.chmod(0o400)
    digest = sqlite_snapshot(source, target)
    assert writer.execute("SELECT count(*) FROM events").fetchone() == (2,)

  restored = tmp_path / "restored.db"
  restored.write_bytes(target.read_bytes())
  assert hashlib.sha256(restored.read_bytes()).hexdigest() == digest
  with closing(sqlite3.connect(f"{restored.as_uri()}?immutable=1", uri=True)) as reader:
    assert reader.execute("SELECT value FROM events").fetchall() == [("committed",)]


def test_missing_source_is_never_created(tmp_path: Path) -> None:
  source = tmp_path / "missing.db"
  with pytest.raises((FileNotFoundError, sqlite3.OperationalError)):
    sqlite_snapshot(source, tmp_path / "backup.db")
  assert not source.exists()
