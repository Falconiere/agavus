"""Migration tests for the live corpus and Planalto stores."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from agavus.corpus import db as corpus_db
from agavus.corpus.httpfixtures import sample_case, sample_text
from agavus.store import live, registry
from agavus.store.live_paths import (
  MigrationRequiredError,
  legacy_corpus_path,
  legacy_search_path,
  store_path,
)


def _legacy_corpus(data: Path) -> None:
  path = legacy_corpus_path(data)
  path.parent.mkdir(parents=True)
  with closing(sqlite3.connect(path)) as conn:
    conn.row_factory = sqlite3.Row
    corpus_db.initialize(conn)
    corpus_db.insert_case(conn, sample_case("case-1"))
    corpus_db.insert_text(conn, sample_text("text-1", "medida protetiva"))


def _legacy_search(data: Path) -> None:
  path = legacy_search_path(data)
  path.parent.mkdir(parents=True)
  with closing(sqlite3.connect(path)) as conn, conn:
    live.initialize_planalto(conn)
    conn.execute(
      "INSERT INTO articles (origin_ref,url,name,number,text) VALUES (?,?,?,?,?)",
      ("https://example.test/law, art. 1", "https://example.test/law", "Lei Teste", "1", "guarda"),
    )
    live.rebuild_planalto(conn)


def test_legacy_corpus_requires_verified_copy_before_live_use(tmp_path: Path) -> None:
  _legacy_corpus(tmp_path)

  with pytest.raises(MigrationRequiredError, match="migrate-store copy"):
    corpus_db.connect(tmp_path)

  assert not store_path(tmp_path).exists()


def test_copy_verifies_both_sources_and_preserves_registry_tables(tmp_path: Path) -> None:
  _legacy_corpus(tmp_path)
  _legacy_search(tmp_path)
  with closing(registry.connect(tmp_path)) as conn, conn:
    conn.execute("INSERT INTO models (id,name) VALUES ('model-1','Modelo')")

  copied = live.migrate(tmp_path)
  checked = live.check(tmp_path)

  assert copied == checked
  assert copied.tables["cases"].rows == 1
  assert copied.tables["texts_fts"].rows == 1
  assert copied.tables["articles"].rows == 1
  assert copied.tables["search"].rows == 1
  with closing(corpus_db.connect(tmp_path)) as conn:
    assert corpus_db.select_cases(conn)[0].id == "case-1"
    assert corpus_db.search_fts(conn, "protetiva", 1, None)[0][0] == "text-1"
    assert conn.execute("SELECT name FROM models").fetchone()[0] == "Modelo"
  with closing(sqlite3.connect(store_path(tmp_path))) as conn:
    assert conn.execute("SELECT name FROM search WHERE search MATCH 'guarda'").fetchone()[0] == (
      "Lei Teste"
    )
  assert live.migrate(tmp_path) == copied


def test_check_rejects_a_legacy_source_changed_after_copy(tmp_path: Path) -> None:
  _legacy_corpus(tmp_path)
  live.migrate(tmp_path)
  with closing(sqlite3.connect(legacy_corpus_path(tmp_path))) as conn, conn:
    conn.execute("UPDATE texts SET text = 'alterado'")

  with pytest.raises(live.VerificationError, match="changed after migration"):
    live.check(tmp_path)


def test_check_accepts_live_growth_after_legacy_retirement(tmp_path: Path) -> None:
  expected_rows = 2
  _legacy_corpus(tmp_path)
  live.migrate(tmp_path)
  legacy_corpus_path(tmp_path).unlink()
  with closing(corpus_db.connect(tmp_path)) as conn:
    corpus_db.insert_text(conn, sample_text("text-2", "guarda compartilhada"))

  report = live.check(tmp_path)

  assert report.tables["texts"].rows == expected_rows
  assert report.tables["texts_fts"].rows == expected_rows
