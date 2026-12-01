"""Synthetic migration checks for Agathe's namespaced dialogue journals."""

import hashlib
import sqlite3
import stat
from pathlib import Path

import pytest

from agavus.store import journals

PRIVATE_MODE = 0o600


def source(data: Path, relative: str, rows: list[tuple[str, str]]) -> Path:
  path = data / "lab" / "dialogues" / relative / "dialogues.sqlite"
  path.parent.mkdir(parents=True, exist_ok=True)
  with sqlite3.connect(path) as conn:
    conn.execute("CREATE TABLE records (id TEXT PRIMARY KEY, value TEXT NOT NULL)")
    conn.executemany("INSERT INTO records VALUES (?,?)", rows)
  return path


def digest(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def test_migrate_preserves_opaque_values_and_never_changes_sources(tmp_path: Path) -> None:
  data = tmp_path / "data"
  root = source(data, ".", [("manifest", '{"suite_sha256":"abc"}')])
  review = source(data, "dev/run/reviews/hash", [("manifest", '{"suite_sha256":"def"}')])
  before = {path: digest(path) for path in (root, review)}

  assert journals.migrate(data) == {".": 1, "dev/run/reviews/hash": 1}
  assert journals.migrate(data) == {".": 1, "dev/run/reviews/hash": 1}
  assert journals.verify(data) == {".": 1, "dev/run/reviews/hash": 1}
  assert {path: digest(path) for path in before} == before
  assert stat.S_IMODE((data / "store" / "agathe.db").stat().st_mode) == PRIVATE_MODE

  with sqlite3.connect(data / "store" / "agathe.db") as conn:
    rows = conn.execute(
      "SELECT namespace,id,value FROM journal_records ORDER BY namespace"
    ).fetchall()
  assert rows == [
    (".", "manifest", '{"suite_sha256":"abc"}'),
    ("dev/run/reviews/hash", "manifest", '{"suite_sha256":"def"}'),
  ]


def test_migrate_refuses_a_conflicting_namespaced_value(tmp_path: Path) -> None:
  data = tmp_path / "data"
  source(data, "dev/run", [("manifest", "first")])
  journals.migrate(data)
  with sqlite3.connect(data / "store" / "agathe.db") as conn:
    conn.execute(
      "UPDATE journal_records SET value='other' WHERE namespace='dev/run' AND id='manifest'"
    )

  with pytest.raises(ValueError, match="collision"):
    journals.migrate(data)


def test_verify_refuses_a_missing_migrated_source(tmp_path: Path) -> None:
  data = tmp_path / "data"
  path = source(data, "dev/run", [("manifest", "first")])
  journals.migrate(data)
  path.unlink()

  with pytest.raises(ValueError, match="missing source"):
    journals.verify(data)


def test_discover_excludes_archives_and_non_journal_databases(tmp_path: Path) -> None:
  data = tmp_path / "data"
  eligible = source(data, "dev/run", [("result/case", "approved")])
  source(data, "revisions/old-probe", [("result/case", "historical")])
  frozen = data / "lab" / "dialogues" / "reserved-search" / "planalto.db"
  frozen.parent.mkdir(parents=True, exist_ok=True)
  with sqlite3.connect(frozen) as conn:
    conn.execute("CREATE TABLE articles (id TEXT PRIMARY KEY)")
  learned = data / "experiments" / "learned" / "run" / "experiment.db"
  learned.parent.mkdir(parents=True)
  with sqlite3.connect(learned) as conn:
    conn.execute("CREATE TABLE state (key TEXT PRIMARY KEY, payload TEXT)")

  assert journals.discover(data) == [("dev/run", eligible)]


def test_plan_prints_every_eligible_source(
  tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
  data = tmp_path / "data"
  path = source(data, "reserved-search", [("indexes", '{"planalto":"hash"}')])

  assert journals.run(["plan", str(data)]) == 0
  assert capsys.readouterr().out.splitlines() == [f"eligible\treserved-search\t1\t{path}"]
