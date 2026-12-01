"""Transactional local checkpoints for individual model turns and judge calls."""

import hashlib
import json
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

from agavus.store.journals import journal_connection


def encoded(value: object) -> str:
  return json.dumps(value, sort_keys=True, ensure_ascii=False)


def fingerprint(value: object) -> str:
  return hashlib.sha256(encoded(value).encode()).hexdigest()


class Journal:
  def __init__(self, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    self.path = folder / "dialogues.sqlite"
    self.folder = folder
    with closing(journal_connection(folder)[0]):
      pass

  def _connection(self) -> tuple[sqlite3.Connection, str | None]:
    return journal_connection(self.folder, initialize=False)

  def get(self, key: str) -> str | None:
    db, namespace = self._connection()
    with closing(db):
      row = (
        db.execute("SELECT value FROM records WHERE id=?", (key,)).fetchone()
        if namespace is None
        else db.execute(
          "SELECT value FROM journal_records WHERE namespace=? AND id=?", (namespace, key)
        ).fetchone()
      )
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
      db, namespace = journal_connection(self.folder, initialize=False, verify_legacy=True)
      with closing(db), db:
        if namespace is None:
          db.execute("INSERT INTO records VALUES (?,?)", (key, value))
        else:
          db.execute(
            "INSERT INTO journal_records(namespace,id,value) VALUES (?,?,?)",
            (namespace, key, value),
          )
    return value

  def store(self, key: str, value: str) -> None:
    self.cached(key, lambda: value)

  def freeze(self, key: str, value: object) -> None:
    if self.cached(key, lambda: encoded(value)) != encoded(value):
      raise ValueError(f"{key} differs from the frozen manifest")
