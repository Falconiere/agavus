"""Verified cutover of the live corpus and Planalto index into Agathe's store."""

import hashlib
import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from agavus.corpus import db as corpus_db
from agavus.store.live_paths import (
  legacy_corpus_path,
  legacy_search_path,
  store_path,
)
from agavus.store.registry import connect as connect_store

CORPUS_TABLES = (
  "meta_watermarks",
  "meta_runs",
  "cases",
  "texts",
  "labels",
  "raw_payloads",
  "embeddings",
)
PLANALTO_TABLES = ("articles",)
PLANALTO_SCHEMA = """
CREATE TABLE IF NOT EXISTS articles (
  id INTEGER PRIMARY KEY, origin_ref TEXT, url TEXT, name TEXT, number TEXT, text TEXT
);
CREATE INDEX IF NOT EXISTS articles_by_ref ON articles (origin_ref);
CREATE INDEX IF NOT EXISTS articles_by_name ON articles (name, number);
CREATE VIRTUAL TABLE IF NOT EXISTS search USING fts5 (
  origin_ref UNINDEXED, url UNINDEXED, name, number, text,
  content = 'articles', content_rowid = 'id', tokenize = 'unicode61 remove_diacritics 2'
);
"""
MIGRATIONS_SCHEMA = """
CREATE TABLE IF NOT EXISTS live_migrations (
  source TEXT PRIMARY KEY, legacy_path TEXT NOT NULL, source_sha256 TEXT NOT NULL,
  table_counts_json TEXT NOT NULL, migrated_at TEXT NOT NULL
)
"""


class VerificationError(RuntimeError):
  """A source or copied table failed content verification."""


@dataclass(frozen=True)
class TableCheck:
  """Logical row count and digest for one table."""

  rows: int
  sha256: str


@dataclass(frozen=True)
class MigrationReport:
  """Verified logical content currently present in the unified store."""

  tables: dict[str, TableCheck]


def initialize_planalto(conn: sqlite3.Connection) -> None:
  """Apply the Planalto article/index component schema."""
  conn.executescript(PLANALTO_SCHEMA)


def rebuild_planalto(conn: sqlite3.Connection, *, commit: bool = True) -> None:
  """Rebuild the external-content search table from canonical article rows."""
  conn.execute("INSERT INTO search (search) VALUES ('rebuild')")
  if commit:
    conn.commit()


def _encoded(value: object) -> bytes:
  if value is None:
    raw = b""
    kind = b"n"
  elif isinstance(value, bytes):
    raw, kind = value, b"b"
  else:
    raw, kind = str(value).encode("utf-8"), type(value).__name__.encode("ascii")
  return kind + b":" + str(len(raw)).encode("ascii") + b":" + raw


def _table_check(conn: sqlite3.Connection, table: str) -> TableCheck:
  schema, separator, name = table.partition(".")
  qualified = f'{schema}."{name}"' if separator else f'"{table}"'
  pragma = f'PRAGMA {schema}.table_info("{name}")' if separator else f'PRAGMA table_info("{table}")'
  columns = conn.execute(pragma).fetchall()
  if not columns:
    raise VerificationError(f"missing table {table}")
  order = ",".join(str(index) for index in range(1, len(columns) + 1))
  digest = hashlib.sha256()
  rows = 0
  for row in conn.execute(f"SELECT * FROM {qualified} ORDER BY {order}"):
    rows += 1
    for value in row:
      encoded = _encoded(value)
      digest.update(str(len(encoded)).encode("ascii") + b":" + encoded)
  return TableCheck(rows, digest.hexdigest())


def _source_digest(checks: dict[str, TableCheck]) -> str:
  payload = [(name, check.rows, check.sha256) for name, check in sorted(checks.items())]
  return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def _checks(conn: sqlite3.Connection, tables: tuple[str, ...]) -> dict[str, TableCheck]:
  return {table: _table_check(conn, table) for table in tables}


def _known_source_tables(
  conn: sqlite3.Connection,
  schema: str,
  ordinary: tuple[str, ...],
  fts: str,
) -> None:
  rows = conn.execute(
    f"SELECT name FROM {schema}.sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
  )
  allowed = {*ordinary, fts}
  allowed.update(fts + suffix for suffix in ("_data", "_idx", "_content", "_docsize", "_config"))
  unknown = sorted(str(row[0]) for row in rows if str(row[0]) not in allowed)
  if unknown:
    raise VerificationError(f"unknown {schema} source tables: {', '.join(unknown)}")


def _copy_tables(
  target: sqlite3.Connection, source: Path, alias: str, tables: tuple[str, ...]
) -> dict[str, TableCheck]:
  uri = f"{source.resolve().as_uri()}?mode=ro"
  target.execute("ATTACH DATABASE ? AS " + alias, (uri,))
  source_checks = {table: _table_check(target, f"{alias}.{table}") for table in tables}
  existing = _checks(target, tables)
  if any(check.rows for check in existing.values()):
    if existing != source_checks:
      raise VerificationError(f"refusing to overwrite differing live {alias} tables")
    return source_checks
  for table in tables:
    target.execute(f'INSERT INTO "{table}" SELECT * FROM {alias}."{table}"')
  copied = _checks(target, tables)
  if copied != source_checks:
    raise VerificationError(f"copied {alias} tables differ from their source")
  return source_checks


def _integrity(conn: sqlite3.Connection) -> None:
  result = str(conn.execute("PRAGMA quick_check").fetchone()[0])
  if result != "ok":
    raise VerificationError(f"SQLite quick_check failed: {result}")


def _record(
  conn: sqlite3.Connection,
  source: str,
  legacy: Path,
  source_checks: dict[str, TableCheck],
  all_checks: dict[str, TableCheck],
) -> None:
  counts = {
    name: {"rows": check.rows, "sha256": check.sha256} for name, check in sorted(all_checks.items())
  }
  conn.execute(
    "INSERT INTO live_migrations VALUES (?,?,?,?,?)",
    (
      source,
      str(legacy),
      _source_digest(source_checks),
      json.dumps(counts, sort_keys=True),
      datetime.now(UTC).isoformat(),
    ),
  )


def _copy_corpus(conn: sqlite3.Connection, legacy: Path) -> dict[str, TableCheck]:
  corpus_db.initialize(conn)
  try:
    with conn:
      source_checks = _copy_tables(conn, legacy, "legacy_corpus", CORPUS_TABLES)
      _known_source_tables(conn, "legacy_corpus", CORPUS_TABLES, "texts_fts")
      source_fts = _table_check(conn, "legacy_corpus.texts_fts")
      corpus_db.rebuild_fts(conn, commit=False)
      fts = _table_check(conn, "texts_fts")
      if fts != source_fts or fts.rows != source_checks["texts"].rows:
        raise VerificationError("texts_fts differs from the verified legacy index")
      conn.execute("INSERT INTO texts_fts(texts_fts) VALUES ('integrity-check')")
      all_checks = source_checks | {"texts_fts": fts}
      _record(conn, "corpus", legacy, source_checks, all_checks)
  finally:
    conn.execute("DETACH DATABASE legacy_corpus")
  return all_checks


def _copy_planalto(conn: sqlite3.Connection, legacy: Path) -> dict[str, TableCheck]:
  initialize_planalto(conn)
  try:
    with conn:
      source_checks = _copy_tables(conn, legacy, "legacy_planalto", PLANALTO_TABLES)
      _known_source_tables(conn, "legacy_planalto", PLANALTO_TABLES, "search")
      source_fts = _table_check(conn, "legacy_planalto.search")
      rebuild_planalto(conn, commit=False)
      fts = _table_check(conn, "search")
      if fts != source_fts or fts.rows != source_checks["articles"].rows:
        raise VerificationError("search differs from the verified legacy index")
      conn.execute("INSERT INTO search(search) VALUES ('integrity-check')")
      all_checks = source_checks | {"search": fts}
      _record(conn, "planalto", legacy, source_checks, all_checks)
  finally:
    conn.execute("DETACH DATABASE legacy_planalto")
  return all_checks


def _open_target(data_dir: Path) -> sqlite3.Connection:
  with closing(connect_store(data_dir)):
    pass
  conn = sqlite3.connect(store_path(data_dir), uri=True)
  conn.row_factory = sqlite3.Row
  conn.execute(MIGRATIONS_SCHEMA)
  return conn


def _current_checks(conn: sqlite3.Connection) -> dict[str, TableCheck]:
  found: dict[str, TableCheck] = {}
  for table in (*CORPUS_TABLES, "texts_fts", *PLANALTO_TABLES, "search"):
    if conn.execute(
      "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
    ).fetchone():
      found[table] = _table_check(conn, table)
  return found


def _verify_markers(conn: sqlite3.Connection, data_dir: Path) -> None:
  for source, legacy, tables, fts in (
    ("corpus", legacy_corpus_path(data_dir), CORPUS_TABLES, "texts_fts"),
    ("planalto", legacy_search_path(data_dir), PLANALTO_TABLES, "search"),
  ):
    row = conn.execute(
      "SELECT source_sha256,table_counts_json FROM live_migrations WHERE source=?", (source,)
    ).fetchone()
    if row is None:
      if legacy.is_file():
        raise VerificationError(f"legacy {source} has not been migrated")
      continue
    if legacy.is_file():
      with closing(sqlite3.connect(f"{legacy.resolve().as_uri()}?mode=ro", uri=True)) as source_db:
        _known_source_tables(source_db, "main", tables, fts)
        source_checks = _checks(source_db, tables)
        actual = _source_digest(source_checks)
        if actual != str(row[0]):
          raise VerificationError(f"legacy {source} changed after migration")
        expected = source_checks | {fts: _table_check(source_db, fts)}
      actual_target = _checks(conn, (*tables, fts))
      if actual_target != expected:
        raise VerificationError(f"unified {source} tables differ from their verified copy")
    else:
      raw: object = json.loads(str(row[1]))
      if not isinstance(raw, dict):
        raise VerificationError(f"invalid {source} migration manifest")
      historic = {
        str(name): TableCheck(int(check["rows"]), str(check["sha256"]))
        for name, check in raw.items()
        if isinstance(check, dict) and "rows" in check and "sha256" in check
      }
      current = _checks(conn, (*tables, fts))
      protected = ("cases", "texts", "raw_payloads", "meta_runs", "articles")
      for table in protected:
        if table in historic and current[table].rows < historic[table].rows:
          raise VerificationError(f"unified {table} lost rows after legacy retirement")
      canonical = "texts" if source == "corpus" else "articles"
      if current[fts].rows != current[canonical].rows:
        raise VerificationError(f"unified {fts} does not cover every {canonical} row")
      conn.execute(f"INSERT INTO {fts}({fts}) VALUES ('integrity-check')")


def check(data_dir: Path) -> MigrationReport:
  """Verify migration evidence, unchanged legacy inputs and unified SQLite integrity."""
  target = store_path(data_dir)
  if not target.is_file():
    if legacy_corpus_path(data_dir).is_file() or legacy_search_path(data_dir).is_file():
      raise VerificationError("legacy databases exist but the unified store does not")
    return MigrationReport({})
  with closing(sqlite3.connect(target)) as conn:
    migration_table = conn.execute(
      "SELECT 1 FROM sqlite_master WHERE type='table' AND name='live_migrations'"
    ).fetchone()
    if migration_table is None:
      conn.execute(MIGRATIONS_SCHEMA)
    _verify_markers(conn, data_dir)
    _integrity(conn)
    return MigrationReport(_current_checks(conn))


def migrate(data_dir: Path) -> MigrationReport:
  """Copy legacy live sources once, verify each logical table and keep sources intact."""
  sources = (
    ("corpus", legacy_corpus_path(data_dir), _copy_corpus),
    ("planalto", legacy_search_path(data_dir), _copy_planalto),
  )
  if not any(path.is_file() for _, path, _ in sources):
    return check(data_dir)
  copied: dict[str, TableCheck] = {}
  already_migrated = False
  with closing(_open_target(data_dir)) as conn:
    for source, path, copier in sources:
      marked = conn.execute("SELECT 1 FROM live_migrations WHERE source=?", (source,)).fetchone()
      if path.is_file() and marked is None:
        copied.update(copier(conn, path))
      elif path.is_file():
        already_migrated = True
    _integrity(conn)
  return check(data_dir) if already_migrated else MigrationReport(copied)
