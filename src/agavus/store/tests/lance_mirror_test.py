"""An immutable Lance mirror remains readable without its source files."""

import shutil
from pathlib import Path

import lancedb
import pytest

from agavus.store.lance_mirror import mirror_table


def test_each_revision_is_an_independent_readable_table(tmp_path: Path) -> None:
  lance = pytest.importorskip("lance")
  db = tmp_path / "db"
  table = lancedb.connect(db).create_table("passages", data=[{"id": "first"}])
  source = db / "passages.lance"
  root = str(tmp_path / "replica")
  first = mirror_table(source, root, {})
  assert mirror_table(source, root, {}) == first

  table.add([{"id": "second"}])
  second = mirror_table(source, root, {})
  assert second != first
  shutil.rmtree(db)

  assert lance.dataset(first).to_table().to_pylist() == [{"id": "first"}]
  assert sorted(lance.dataset(second).to_table().column("id").to_pylist()) == ["first", "second"]
