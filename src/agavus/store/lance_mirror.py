"""Publish a self-contained copy of one committed Lance table revision."""

import fcntl
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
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


def filesystem(uri: str, options: dict[str, str]) -> fs.FileSystem:
  """Open the destination using the credentials of the executing host."""
  if uri.startswith("s3://"):
    return fs.S3FileSystem(
      region=options["aws_region"],
      endpoint_override=options["aws_endpoint"],
      background_writes=False,
      request_timeout=180,
    )
  return fs.LocalFileSystem()


def manifest_path(source: Path, version: int) -> Path:
  """Resolve either Lance manifest naming scheme."""
  versions = source / "_versions"
  path = versions / f"{(1 << 64) - 1 - version:020d}.manifest"
  return path if path.exists() else versions / f"{version}.manifest"


@dataclass
class Destination:
  """Remote inventory shared by the commits in one catch-up run."""

  root: str
  remote: fs.FileSystem
  sizes: dict[str, int | None] = field(init=False)
  confirmed: set[Path] = field(default_factory=set, init=False)

  def __post_init__(self) -> None:
    self.sizes = destination_sizes(self.remote, self.root)


def copy_payload(source: Path, paths: set[Path], manifest: Path, dest: Destination) -> None:
  """Publish immutable dependencies before their manifest, reusing verified files."""
  root, remote = dest.root, dest.remote
  relative = manifest.relative_to(source)
  if relative not in paths:
    raise ValueError("Lance revision is missing its manifest")
  paths.remove(relative)

  def copy(path: Path) -> None:
    key = f"{root}/{path.as_posix()}"
    expected = (source / path).stat().st_size
    if dest.sizes.get(key) == expected:
      return
    if isinstance(remote, fs.LocalFileSystem):
      remote.create_dir(str(Path(key).parent))
    fs.copy_files(str(source / path), key, destination_filesystem=remote, use_threads=False)
    if remote.get_file_info(key).size != expected:
      raise ValueError(f"Incomplete Lance object {key}")

  with ThreadPoolExecutor(max_workers=4) as pool:
    list(pool.map(copy, sorted(paths - dest.confirmed)))
  copy(relative)
  dest.confirmed.update(paths)


def destination_sizes(remote: fs.FileSystem, root: str) -> dict[str, int | None]:
  """List completed objects, including payloads left by an interrupted upload."""
  listed = remote.get_file_info(fs.FileSelector(root, recursive=True, allow_not_found=True))
  return {entry.path: entry.size for entry in listed}


def open_replica(uri: str, options: dict[str, str]) -> lance.LanceDataset | None:
  """Treat only a missing dataset as an empty destination."""
  try:
    return lance.dataset(uri, storage_options=options)
  except ValueError as exc:
    if "was not found" not in str(exc):
      raise
    return None


def verify(table: lance.LanceDataset, replica: lance.LanceDataset) -> None:
  """Verify that the published revision is independently queryable."""
  if (
    replica.schema != table.schema
    or replica.count_rows() != table.count_rows()
    or {i.name for i in replica.describe_indices()} != {i.name for i in table.describe_indices()}
  ):
    raise ValueError("Lance copy failed verification")


def mirror_table(source: Path, root: str, storage_options: dict[str, str]) -> str:
  """Reuse an immutable revision after checking its schema, row count and indices."""
  table = lance.dataset(str(source))
  version = table.version
  manifest = manifest_path(source, version)
  digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
  uri = f"{root}/{digest}/{source.name}"
  replica = open_replica(uri, storage_options)
  if replica is None:
    paths = referenced_paths(table, source)
    if paths is None:
      replica = table.deep_clone(uri, version, storage_options=storage_options)
    else:
      remote = filesystem(uri, storage_options)
      key = uri.removeprefix("s3://")
      copy_payload(source, paths, manifest, Destination(key, remote))
      replica = lance.dataset(uri, storage_options=storage_options)
  verify(table, replica)
  return uri


def mirror_live_table(source: Path, root: str, storage_options: dict[str, str]) -> int:
  """Bootstrap at the current commit, then publish new commits in version order."""
  latest = lance.dataset(str(source))
  uri = f"{root}/{source.name}"
  key = uri.removeprefix("s3://")
  remote = filesystem(uri, storage_options)
  replica = open_replica(uri, storage_options)
  start = latest.version
  if replica is not None:
    previous = manifest_path(source, replica.version)
    if replica.version > latest.version or not previous.is_file():
      raise ValueError(f"Source history diverged for {source.name}")
    with remote.open_input_stream(f"{key}/{previous.relative_to(source).as_posix()}") as stream:
      if stream.read() != previous.read_bytes():
        raise ValueError(f"Conflicting manifest for {source.name} version {replica.version}")
    if replica.version == latest.version:
      verify(latest, replica)
      return latest.version
    start = replica.version + 1

  dest = Destination(key, remote)
  for version in range(start, latest.version + 1):
    table = latest if version == latest.version else lance.dataset(str(source), version=version)
    paths = referenced_paths(table, source)
    if paths is None:
      raise ValueError(f"External Lance bases require a separate live destination: {source.name}")
    copy_payload(source, paths, manifest_path(source, version), dest)
  verify(latest, lance.dataset(uri, version=latest.version, storage_options=storage_options))
  return latest.version


def watch(folder: Path, root: str, options: dict[str, str]) -> None:
  """Poll the writer's manifest directories and resume from the last published commit."""
  seen: dict[Path, tuple[int, int]] = {}
  with (folder.parent / ".rustfs-live.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    while True:
      for source in sorted(folder.glob("*.lance")):
        stat = (source / "_versions").stat()
        stamp = (stat.st_ino, stat.st_mtime_ns)
        if seen.get(source) == stamp:
          continue
        try:
          version = mirror_live_table(source, root, options)
        except (OSError, ValueError, RuntimeError) as exc:
          print(f"Retrying {source.name}: {exc}", file=sys.stderr, flush=True)
          continue
        seen[source] = stamp
        print(f"Published {source.name} version {version}", flush=True)
      time.sleep(5)


def main() -> None:
  """Run on the writer host and emit only the verified table names and S3 URIs."""
  folder, root, endpoint = sys.argv[1:4]
  tables = sorted(p for p in Path(folder).iterdir() if p.is_dir() and p.suffix == ".lance")
  if not tables:
    raise ValueError("No Lance tables on the writer host")
  options = {
    "aws_endpoint": endpoint,
    "aws_region": "us-east-1",
    "aws_virtual_hosted_style_request": "false",
  }
  if sys.argv[4:] == ["--watch"]:
    watch(Path(folder), root, options)
    return
  print(json.dumps({p.stem: mirror_table(p, root, options) for p in tables}))


if __name__ == "__main__":
  main()
