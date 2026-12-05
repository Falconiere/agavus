"""An immutable Lance mirror remains readable without its source files."""

import hashlib
import os
import shutil
from pathlib import Path

import lancedb
import pytest

from agavus.store.lance_mirror import mirror_live_table, mirror_table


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


def test_interrupted_upload_reuses_complete_file_and_repairs_truncated_one(tmp_path: Path) -> None:
  lance = pytest.importorskip("lance")
  source = tmp_path / "writer" / "items.lance"
  table = lancedb.connect(source.parent).create_table("items", data=[{"id": "one"}])
  table.add([{"id": "two"}])
  version = table.version
  snapshot = lance.dataset(str(source))
  tracked = snapshot.tracked_files(min_version=version).read_all().to_pylist()
  manifest = next(source / row["path"] for row in tracked if row["type"] == "manifest")
  digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
  root = tmp_path / "remote"
  target = root / digest / source.name
  whole, cut = sorted(row["path"] for row in tracked if row["type"] == "data file")
  copied = target / whole
  copied.parent.mkdir(parents=True)
  shutil.copyfile(source / whole, copied)
  os.utime(copied, ns=(1_000_000_000, 1_000_000_000))
  before = copied.stat()
  (target / cut).write_bytes((source / cut).read_bytes()[:8])

  uri = mirror_table(source, str(root), {})
  assert Path(uri) == target
  assert copied.stat().st_mtime_ns == before.st_mtime_ns
  assert (target / cut).read_bytes() == (source / cut).read_bytes()
  shutil.rmtree(source)
  restored = lance.dataset(uri)
  assert restored.version == version
  assert sorted(restored.to_table().column("id").to_pylist()) == ["one", "two"]


def test_live_mirror_advances_in_place_and_keeps_the_previous_revision(tmp_path: Path) -> None:
  lance = pytest.importorskip("lance")
  source = tmp_path / "writer" / "docs.lance"
  root = tmp_path / "live"
  target = root / source.name
  original = [{"id": "keep"}, {"id": "revoke"}]
  table = lancedb.connect(source.parent).create_table("docs", data=original)
  first = mirror_live_table(source, str(root), {})
  assert first == table.version
  (fragment,) = (target / "data").glob("*.lance")
  os.utime(fragment, (1, 1))
  transferred = fragment.stat().st_mtime_ns

  table.add([{"id": "new"}])
  table.delete("id = 'revoke'")
  assert mirror_live_table(source, str(root), {}) == table.version
  assert fragment.stat().st_mtime_ns == transferred
  latest = lance.dataset(str(target))
  assert latest.version == table.version
  assert sorted(latest.to_table().column("id").to_pylist()) == ["keep", "new"]
  assert lance.dataset(str(target), version=first).to_table().to_pylist() == original


def test_live_mirror_preserves_conflicting_published_manifest(tmp_path: Path) -> None:
  lance = pytest.importorskip("lance")
  writer = tmp_path / "source"
  remote = tmp_path / "published"
  table_name = "entries"
  incoming = lancedb.connect(writer).create_table(table_name, data=[{"id": "incoming"}])
  existing = lancedb.connect(remote).create_table(table_name, data=[{"id": "published"}])
  assert incoming.version == existing.version
  source = writer / f"{table_name}.lance"
  destination = remote / source.name
  (manifest,) = (destination / "_versions").glob("*.manifest")
  published = manifest.read_bytes()

  with pytest.raises(ValueError):
    mirror_live_table(source, str(remote), {})
  assert manifest.read_bytes() == published
  assert lance.dataset(str(destination)).to_table().to_pylist() == [{"id": "published"}]
