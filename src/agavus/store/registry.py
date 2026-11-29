"""Schema and connection for the unified store (rebuildable cache, never in git)."""

import sqlite3
from pathlib import Path

SCHEMA_VERSION = 1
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
CREATE INDEX IF NOT EXISTS idx_transcripts_model ON transcripts(model_id);
CREATE INDEX IF NOT EXISTS idx_scores_transcript ON scores(transcript_id);
CREATE INDEX IF NOT EXISTS idx_knowledge_source ON knowledge(source);
"""


def connect(data_dir: Path) -> sqlite3.Connection:
  """Open (creating if needed) the store under the configured data dir."""
  folder = data_dir / "store"
  folder.mkdir(parents=True, exist_ok=True)
  conn = sqlite3.connect(folder / "agathe.db")
  conn.executescript(SCHEMA)
  conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
  return conn
