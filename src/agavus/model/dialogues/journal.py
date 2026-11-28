"""Transactional local checkpoints for individual model turns and judge calls."""

import hashlib
import json
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path


def encoded(value: object) -> str:
  return json.dumps(value, sort_keys=True, ensure_ascii=False)


def fingerprint(value: object) -> str:
  return hashlib.sha256(encoded(value).encode()).hexdigest()


class Journal:
  def __init__(self, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    self.path = folder / "dialogues.sqlite"
    with closing(sqlite3.connect(self.path)) as db, db:
      db.execute("CREATE TABLE IF NOT EXISTS records (id TEXT PRIMARY KEY, value TEXT NOT NULL)")

  def get(self, key: str) -> str | None:
    with closing(sqlite3.connect(self.path)) as db:
      row = db.execute("SELECT value FROM records WHERE id=?", (key,)).fetchone()
    return str(row[0]) if row else None

  def cached(self, key: str, compute: Callable[[], str]) -> str:
    """Commit each completed call; a crash never records a partial reply."""
    value = self.get(key)
    if value is not None:
      return value
    # Independent requests may run concurrently. A killed worker releases its SQLite lock.
    lock = self.path.with_suffix(f".{fingerprint(key)[:2]}.lock")
    with closing(sqlite3.connect(lock, timeout=600)) as lease, lease:
      lease.execute("BEGIN IMMEDIATE")
      existing = self.get(key)
      if existing is not None:
        return existing
      value = compute()
      with closing(sqlite3.connect(self.path, timeout=600)) as db, db:
        db.execute("INSERT INTO records VALUES (?,?)", (key, value))
    return value

  def store(self, key: str, value: str) -> None:
    self.cached(key, lambda: value)

  def freeze(self, key: str, value: object) -> None:
    if self.cached(key, lambda: encoded(value)) != encoded(value):
      raise ValueError(f"{key} differs from the frozen manifest")
