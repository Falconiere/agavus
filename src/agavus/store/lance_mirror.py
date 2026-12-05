"""Publish a self-contained copy of one committed Lance table revision."""

import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import lance
from pyarrow import fs


def referenced_paths(table: lance.LanceDataset, source: Path) -> set[Path] | None:
  """Enumerate only the files needed by this exact, locally stored revision."""
  bases: set[str] = set()
  paths: set[Path] = set()
  for batch in table.tracked_files(min_version=table.version):
    for row in batch.to_pylist():
      if row["version"] != table.version:
        continue
      path = Path(row["path"])
      bases.add(row["base_uri"])
      if path.is_absolute() or ".." in path.parts:
        raise ValueError("Invalid Lance file path")
      paths.add(path)
  return paths if all(Path(base).resolve() == source.resolve() for base in bases) else None


def copy_revision(
  table: lance.LanceDataset, source: Path, manifest: Path, uri: str, options: dict[str, str]
) -> None:
  """Resume completed objects and make the manifest visible after every payload is durable."""
  paths = referenced_paths(table, source)
  if paths is None:
    # Lance resolves external bases when cloning a shallow dataset.
    table.deep_clone(uri, table.version, storage_options=options)
    return
  remote: fs.FileSystem
  if uri.startswith("s3://"):
    remote = fs.S3FileSystem(
      region=options["aws_region"],
      endpoint_override=options["aws_endpoint"],
      background_writes=False,
      request_timeout=180,
    )
  else:
    remote = fs.LocalFileSystem()
  root = uri.removeprefix("s3://")
  listed = remote.get_file_info(fs.FileSelector(root, recursive=True, allow_not_found=True))
  sizes = {entry.path: entry.size for entry in listed}
  relative = manifest.relative_to(source)
  if relative not in paths:
    raise ValueError("Lance revision is missing its manifest")
  paths.remove(relative)

  def copy(path: Path) -> None:
    key = f"{root}/{path.as_posix()}"
    expected = (source / path).stat().st_size
    if sizes.get(key) == expected:
      return
    if isinstance(remote, fs.LocalFileSystem):
      remote.create_dir(str(Path(key).parent))
    fs.copy_files(str(source / path), key, destination_filesystem=remote, use_threads=False)
    if remote.get_file_info(key).size != expected:
      raise ValueError(f"Incomplete Lance object {key}")

  with ThreadPoolExecutor(max_workers=4) as pool:
    list(pool.map(copy, sorted(paths)))
  copy(relative)


def mirror_table(source: Path, root: str, storage_options: dict[str, str]) -> str:
  """Reuse an immutable revision after checking its schema, row count and indices."""
  table = lance.dataset(str(source))
  version = table.version
  versions = source / "_versions"
  manifest = versions / f"{(1 << 64) - 1 - version:020d}.manifest"
  if not manifest.exists():
    manifest = versions / f"{version}.manifest"
  digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
  uri = f"{root}/{digest}/{source.name}"
  try:
    replica = lance.dataset(uri, storage_options=storage_options)
  except ValueError as exc:
    if "was not found" not in str(exc):
      raise
    copy_revision(table, source, manifest, uri, storage_options)
    replica = lance.dataset(uri, storage_options=storage_options)
  if (
    replica.schema != table.schema
    or replica.count_rows() != table.count_rows()
    or {i.name for i in replica.describe_indices()} != {i.name for i in table.describe_indices()}
  ):
    raise ValueError(f"Lance copy failed verification for {source.name}")
  return uri


def main() -> None:
  """Run on the writer host and emit only the verified table names and S3 URIs."""
  folder, root, endpoint = sys.argv[1:]
  tables = sorted(p for p in Path(folder).iterdir() if p.is_dir() and p.suffix == ".lance")
  if not tables:
    raise ValueError("No Lance tables on the writer host")
  options = {
    "aws_endpoint": endpoint,
    "aws_region": "us-east-1",
    "aws_virtual_hosted_style_request": "false",
  }
  print(json.dumps({p.stem: mirror_table(p, root, options) for p in tables}))


if __name__ == "__main__":
  main()
