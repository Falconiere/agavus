"""Namespaced dialogue journals and their non-destructive store migration."""

import argparse
import hashlib
import sqlite3
import sys
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from typing import cast

from agavus.store.registry import open_store

SCHEMA = """
CREATE TABLE IF NOT EXISTS journal_records (
  namespace TEXT NOT NULL,
  id TEXT NOT NULL,
  value TEXT NOT NULL,
  PRIMARY KEY (namespace, id)
);
CREATE TABLE IF NOT EXISTS journal_sources (
  namespace TEXT PRIMARY KEY,
  source_path TEXT UNIQUE NOT NULL,
  content_sha256 TEXT NOT NULL,
  record_count INTEGER NOT NULL
);
"""
SOURCE_SCHEMA = [(0, "id", "TEXT", 0, None, 1), (1, "value", "TEXT", 1, None, 0)]
SourceRows = list[tuple[str, str]]


def connect(data_dir: Path) -> sqlite3.Connection:
  """Open the unified store and ensure the journal-owned tables exist."""
  conn = open_store(data_dir, timeout=600)
  conn.executescript(SCHEMA)
  return conn


def location(folder: Path) -> tuple[Path, str | None]:
  """Return the database and namespace for a journal folder.

  Folders outside data/lab/dialogues retain a local database for isolated callers and tests.
  """
  resolved = folder.resolve()
  for root in (resolved, *resolved.parents):
    if root.name == "dialogues" and root.parent.name == "lab":
      relative_path = resolved.relative_to(root)
      if relative_path.parts and relative_path.parts[0] == "revisions":
        return resolved / "dialogues.sqlite", None
      relative = relative_path.as_posix()
      return root.parent.parent, relative or "."
  return resolved / "dialogues.sqlite", None


def journal_connection(
  folder: Path, *, initialize: bool = True, verify_legacy: bool = False
) -> tuple[sqlite3.Connection, str | None]:
  """Open one local or unified journal location."""
  target, namespace = location(folder)
  if namespace is None:
    conn = sqlite3.connect(target, timeout=600)
    if initialize:
      conn.execute("CREATE TABLE IF NOT EXISTS records (id TEXT PRIMARY KEY, value TEXT NOT NULL)")
    return conn, None
  if initialize or verify_legacy:
    _require_migrated(target, namespace, folder / "dialogues.sqlite")
  if initialize:
    return connect(target), namespace
  return open_store(target, timeout=600), namespace


def _require_migrated(data_dir: Path, namespace: str, source: Path) -> None:
  """Refuse to split a legacy journal from a missing or stale unified copy."""
  if not source.is_file():
    return
  store = data_dir / "store" / "agathe.db"
  if not store.is_file():
    raise ValueError(f"migrate legacy dialogue journal before use: {source}")
  rows = _read_source(source)
  uri = f"{store.resolve().as_uri()}?mode=ro"
  with closing(sqlite3.connect(uri, uri=True)) as conn:
    tables = {
      str(row[0])
      for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
        " AND name IN ('journal_records','journal_sources')"
      )
    }
    registered = (
      conn.execute(
        "SELECT source_path,content_sha256,record_count FROM journal_sources WHERE namespace=?",
        (namespace,),
      ).fetchone()
      if "journal_sources" in tables
      else None
    )
    stored = (
      {
        (str(key), str(value))
        for key, value in conn.execute(
          "SELECT id,value FROM journal_records WHERE namespace=?", (namespace,)
        )
      }
      if "journal_records" in tables
      else set()
    )
  expected = (_source_path(data_dir, source), _fingerprint(rows), len(rows))
  if registered is None:
    raise ValueError(f"migrate legacy dialogue journal before use: {source}")
  if cast(tuple[object, ...], registered) != expected:
    raise ValueError(f"legacy dialogue journal changed after migration: {source}")
  if not set(rows).issubset(stored):
    raise ValueError(f"unified journal differs from migration: {source}")


def discover(data_dir: Path) -> list[tuple[str, Path]]:
  """List exact legacy journal sources, excluding the named revisions archive."""
  root = data_dir / "lab" / "dialogues"
  if not root.is_dir():
    return []
  sources = []
  for path in sorted(root.rglob("dialogues.sqlite")):
    relative = path.parent.relative_to(root)
    if relative.parts and relative.parts[0] == "revisions":
      continue
    namespace = relative.as_posix() if relative.parts else "."
    _read_source(path)
    sources.append((namespace, path))
  return sources


def _read_source(path: Path) -> SourceRows:
  uri = f"{path.resolve().as_uri()}?mode=ro"
  with closing(sqlite3.connect(uri, uri=True)) as conn:
    schema = conn.execute("PRAGMA table_info(records)").fetchall()
    tables = conn.execute(
      "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    if schema != SOURCE_SCHEMA or tables != [("records",)]:
      raise ValueError(f"not a dialogue journal: {path}")
    rows = conn.execute("SELECT id,value FROM records ORDER BY id").fetchall()
  return [(str(key), str(value)) for key, value in rows]


def _fingerprint(rows: SourceRows) -> str:
  digest = hashlib.sha256()
  for key, value in rows:
    for field in (key, value):
      payload = field.encode()
      digest.update(len(payload).to_bytes(8, "big"))
      digest.update(payload)
  return digest.hexdigest()


def _source_path(data_dir: Path, path: Path) -> str:
  return path.resolve().relative_to(data_dir.resolve()).as_posix()


def _merge(
  conn: sqlite3.Connection, data_dir: Path, namespace: str, path: Path, rows: SourceRows
) -> None:
  relative = _source_path(data_dir, path)
  registered = conn.execute(
    "SELECT source_path FROM journal_sources WHERE namespace=?", (namespace,)
  ).fetchone()
  if registered is not None and str(registered[0]) != relative:
    raise ValueError(f"journal namespace collision: {namespace}")
  owner = conn.execute(
    "SELECT namespace FROM journal_sources WHERE source_path=?", (relative,)
  ).fetchone()
  if owner is not None and str(owner[0]) != namespace:
    raise ValueError(f"journal source collision: {relative}")
  for key, value in rows:
    existing = conn.execute(
      "SELECT value FROM journal_records WHERE namespace=? AND id=?", (namespace, key)
    ).fetchone()
    if existing is not None and str(existing[0]) != value:
      raise ValueError(f"journal record collision: {namespace}/{key}")
    conn.execute(
      "INSERT OR IGNORE INTO journal_records(namespace,id,value) VALUES (?,?,?)",
      (namespace, key, value),
    )
  conn.execute(
    "INSERT INTO journal_sources VALUES (?,?,?,?)"
    " ON CONFLICT(namespace) DO UPDATE SET content_sha256=excluded.content_sha256,"
    " record_count=excluded.record_count",
    (namespace, relative, _fingerprint(rows), len(rows)),
  )


def migrate(data_dir: Path) -> dict[str, int]:
  """Copy eligible sources into the store without modifying the source databases."""
  loaded = [(namespace, path, _read_source(path)) for namespace, path in discover(data_dir)]
  conn = connect(data_dir)
  with closing(conn), conn:
    for namespace, path, rows in loaded:
      _merge(conn, data_dir, namespace, path, rows)
  return {namespace: len(rows) for namespace, _, rows in loaded}


def verify(data_dir: Path) -> dict[str, int]:
  """Verify every eligible source row and migration fingerprint against the store."""
  conn = connect(data_dir)
  counts: dict[str, int] = {}
  with closing(conn):
    registered = conn.execute("SELECT namespace,source_path FROM journal_sources").fetchall()
    for namespace, relative in registered:
      if not (data_dir / str(relative)).is_file():
        raise ValueError(f"missing source for journal namespace: {namespace}")
    for namespace, path in discover(data_dir):
      rows = _read_source(path)
      ledger = conn.execute(
        "SELECT source_path,content_sha256,record_count FROM journal_sources WHERE namespace=?",
        (namespace,),
      ).fetchone()
      expected = (_source_path(data_dir, path), _fingerprint(rows), len(rows))
      if ledger is None or cast(tuple[object, ...], ledger) != expected:
        raise ValueError(f"journal source not verified: {namespace}")
      for key, value in rows:
        stored = conn.execute(
          "SELECT value FROM journal_records WHERE namespace=? AND id=?", (namespace, key)
        ).fetchone()
        if stored is None or str(stored[0]) != value:
          raise ValueError(f"journal record not verified: {namespace}/{key}")
      counts[namespace] = len(rows)
  return counts


def _parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(prog="python -m agavus.store.journals")
  parser.add_argument("action", choices=("plan", "migrate", "verify"))
  parser.add_argument("data_dir", type=Path)
  return parser


def run(arguments: Sequence[str]) -> int:
  """Plan, copy or verify the exact eligible journal sources."""
  options = _parser().parse_args(arguments)
  sources = discover(options.data_dir)
  if options.action == "plan":
    for namespace, path in sources:
      print(f"eligible\t{namespace}\t{len(_read_source(path))}\t{path}")
    return 0
  counts = migrate(options.data_dir) if options.action == "migrate" else verify(options.data_dir)
  completed = "migrated" if options.action == "migrate" else "verified"
  for namespace, path in sources:
    print(f"{completed}\t{namespace}\t{counts[namespace]}\t{path}")
  return 0


if __name__ == "__main__":
  sys.exit(run(sys.argv[1:]))
