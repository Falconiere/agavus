"""Schema and connection for the unified store (rebuildable cache, never in git)."""

import os
import sqlite3
from pathlib import Path

SCHEMA_VERSION = 4
SCHEMA = """
CREATE TABLE IF NOT EXISTS models (
  id TEXT PRIMARY KEY, blind TEXT, name TEXT NOT NULL, base TEXT, family TEXT,
  params_b REAL, source TEXT, access TEXT, license TEXT, notes TEXT
);
CREATE TABLE IF NOT EXISTS runs (
  id INTEGER PRIMARY KEY, label TEXT UNIQUE NOT NULL, kind TEXT NOT NULL,
  started TEXT, finished TEXT, config_json TEXT, status TEXT
);
CREATE TABLE IF NOT EXISTS run_models (
  run_id INTEGER NOT NULL REFERENCES runs(id),
  model_id TEXT NOT NULL REFERENCES models(id),
  PRIMARY KEY (run_id, model_id)
);
CREATE TABLE IF NOT EXISTS items (
  id TEXT PRIMARY KEY, dim TEXT, title TEXT, turns_json TEXT NOT NULL,
  judge_notes TEXT, frozen_version TEXT NOT NULL DEFAULT 'v1'
);
CREATE TABLE IF NOT EXISTS transcripts (
  id INTEGER PRIMARY KEY,
  run_id INTEGER NOT NULL REFERENCES runs(id),
  model_id TEXT NOT NULL REFERENCES models(id),
  item_id TEXT NOT NULL REFERENCES items(id),
  blind TEXT, turns_json TEXT NOT NULL, gen_params TEXT, wall_s REAL, generated_at TEXT,
  UNIQUE (run_id, model_id, item_id)
);
CREATE TABLE IF NOT EXISTS scores (
  id INTEGER PRIMARY KEY,
  transcript_id INTEGER NOT NULL REFERENCES transcripts(id),
  judge TEXT NOT NULL, score INTEGER,
  cs INTEGER DEFAULT 0, var INTEGER DEFAULT 0, cult INTEGER DEFAULT 0, hall INTEGER DEFAULT 0,
  ort INTEGER DEFAULT 0, ger INTEGER DEFAULT 0, reg INTEGER DEFAULT 0,
  notes TEXT, scored_at TEXT,
  UNIQUE (transcript_id, judge)
);
CREATE TABLE IF NOT EXISTS verdicts (
  id INTEGER PRIMARY KEY, run_id INTEGER REFERENCES runs(id), model_id TEXT,
  mean REAL, dim_means_json TEXT, flags_json TEXT, gates_json TEXT,
  summary TEXT, authority TEXT, decided_at TEXT
);
CREATE TABLE IF NOT EXISTS decisions (
  id INTEGER PRIMARY KEY, subject TEXT NOT NULL, decision TEXT NOT NULL,
  authority TEXT, evidence TEXT, decided_at TEXT
);
CREATE TABLE IF NOT EXISTS knowledge (
  id INTEGER PRIMARY KEY, source TEXT NOT NULL, origin_ref TEXT NOT NULL,
  text TEXT NOT NULL, license TEXT, lgpd_class TEXT, imported_at TEXT
);
CREATE TABLE IF NOT EXISTS distillation_runs (
  run_id TEXT PRIMARY KEY, store_run_id INTEGER UNIQUE NOT NULL REFERENCES runs(id),
  teacher TEXT NOT NULL, judge TEXT NOT NULL, student_base TEXT NOT NULL, rubric TEXT,
  extras_json TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS distillation_rows (
  run_id TEXT NOT NULL REFERENCES distillation_runs(run_id), item_id TEXT NOT NULL,
  area TEXT NOT NULL, source TEXT NOT NULL, origin_ref TEXT NOT NULL, license TEXT NOT NULL,
  question TEXT NOT NULL, answer TEXT NOT NULL, review_json TEXT,
  accepted INTEGER NOT NULL, filter_reason TEXT NOT NULL,
  judge_models_json TEXT NOT NULL DEFAULT '[]',
  extras_json TEXT NOT NULL DEFAULT '{}', payload_json TEXT NOT NULL,
  PRIMARY KEY (run_id, item_id)
);
CREATE TABLE IF NOT EXISTS distillation_students (
  run_id TEXT NOT NULL REFERENCES distillation_runs(run_id),
  model_id TEXT NOT NULL REFERENCES models(id), checkpoint_path TEXT NOT NULL,
  weights_sha256 TEXT NOT NULL, train_sha256 TEXT NOT NULL,
  PRIMARY KEY (run_id, model_id)
);
CREATE INDEX IF NOT EXISTS idx_transcripts_model ON transcripts(model_id);
CREATE INDEX IF NOT EXISTS idx_scores_transcript ON scores(transcript_id);
CREATE INDEX IF NOT EXISTS idx_knowledge_source ON knowledge(source);
CREATE INDEX IF NOT EXISTS idx_distillation_rows_run ON distillation_rows(run_id);
"""


def _migrate_distillation(conn: sqlite3.Connection, table: str, columns: dict[str, str]) -> None:
  existing = {str(row[1]) for row in conn.execute(f"PRAGMA table_info({table})")}
  for name, definition in columns.items():
    if name not in existing:
      conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")


def private_store_path(data_dir: Path) -> Path:
  """Create the live database with the same owner-only access as the source corpus."""
  folder = data_dir / "store"
  folder.mkdir(mode=0o700, parents=True, exist_ok=True)
  path = folder / "agathe.db"
  fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
  try:
    mode = os.fstat(fd).st_mode
    if mode & 0o077:
      os.fchmod(fd, mode & 0o600)
  finally:
    os.close(fd)
  return path


def open_store(data_dir: Path, *, timeout: float = 5.0) -> sqlite3.Connection:
  """Allow dashboard snapshot reads while a local writer is importing or training."""
  conn = sqlite3.connect(private_store_path(data_dir), timeout=timeout)
  try:
    if conn.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
      mode = conn.execute("PRAGMA journal_mode=WAL").fetchone()[0]
      if mode != "wal":
        raise sqlite3.OperationalError(f"unified store requires WAL; SQLite returned {mode}")
  except sqlite3.Error:
    conn.close()
    raise
  return conn


def connect(data_dir: Path) -> sqlite3.Connection:
  """Open the private store, creating its registry tables when needed."""
  conn = open_store(data_dir)
  conn.executescript(SCHEMA)
  _migrate_distillation(
    conn, "distillation_runs", {"rubric": "TEXT", "extras_json": "TEXT NOT NULL DEFAULT '{}'"}
  )
  _migrate_distillation(
    conn,
    "distillation_rows",
    {
      "judge_models_json": "TEXT NOT NULL DEFAULT '[]'",
      "extras_json": "TEXT NOT NULL DEFAULT '{}'",
    },
  )
  if conn.execute("PRAGMA user_version").fetchone()[0] != SCHEMA_VERSION:
    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
  return conn
