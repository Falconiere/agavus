"""Paths and pre-cutover guards for live unified-store components."""

import sqlite3
from contextlib import closing
from pathlib import Path

STORE_FILE = Path("store/agathe.db")
LEGACY_CORPUS_FILE = Path("processed/corpus.db")
LEGACY_SEARCH_FILE = Path("lab/text/planalto/search.db")


class MigrationRequiredError(RuntimeError):
  """A legacy live store must be copied and verified before use."""


def store_path(data_dir: Path) -> Path:
  return data_dir / STORE_FILE


def legacy_corpus_path(data_dir: Path) -> Path:
  return data_dir / LEGACY_CORPUS_FILE


def legacy_search_path(data_dir: Path) -> Path:
  return data_dir / LEGACY_SEARCH_FILE


def _read(path: Path) -> sqlite3.Connection:
  return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)


def _has_table(path: Path, table: str) -> bool:
  if not path.is_file():
    return False
  with closing(_read(path)) as conn:
    row = conn.execute(
      "SELECT 1 FROM sqlite_master WHERE type IN ('table','view') AND name=?", (table,)
    ).fetchone()
    return row is not None


def _has_marker(path: Path, source: str) -> bool:
  if not _has_table(path, "live_migrations"):
    return False
  with closing(_read(path)) as conn:
    return (
      conn.execute("SELECT 1 FROM live_migrations WHERE source=?", (source,)).fetchone() is not None
    )


def _component_path(data_dir: Path, source: str, anchor: str, legacy: Path) -> Path:
  target = store_path(data_dir)
  if legacy.is_file() and (not _has_table(target, anchor) or not _has_marker(target, source)):
    raise MigrationRequiredError(
      f"legacy {source} store exists at {legacy}; run `agavus migrate-store copy` first"
    )
  return target


def corpus_path(data_dir: Path) -> Path:
  """Unified corpus path, refusing to shadow an unmigrated legacy corpus."""
  return _component_path(data_dir, "corpus", "texts", legacy_corpus_path(data_dir))


def planalto_path(data_dir: Path) -> Path:
  """Unified Planalto path, refusing to shadow an unmigrated legacy index."""
  return _component_path(data_dir, "planalto", "articles", legacy_search_path(data_dir))
