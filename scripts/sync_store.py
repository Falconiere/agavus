"""Mirror committed local store snapshots to the private Agathe RustFS bucket."""

import fcntl
import gzip
import hashlib
import json
import shlex
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from pyarrow import fs

from agavus.config.settings import load_settings
from agavus.store import lance_mirror
from agavus.store.live_paths import store_path


@dataclass(frozen=True)
class Deployment:
  """Private runtime coordinates supplied by the operator."""

  project: str
  vault: str
  endpoint: str
  bucket: str


def sqlite_snapshot(source: Path, target: Path) -> str:
  """Back up committed rows, including WAL pages, into a checked standalone database."""
  with (
    closing(sqlite3.connect(f"{source.resolve().as_uri()}?mode=ro", uri=True)) as reader,
    closing(sqlite3.connect(target)) as writer,
  ):
    reader.backup(writer, pages=1024)
    writer.execute("PRAGMA journal_mode=DELETE")
    writer.execute(f"PRAGMA mmap_size={target.stat().st_size}")
    if writer.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
      raise ValueError("SQLite snapshot failed quick_check")
  with target.open("rb") as stream:
    return hashlib.file_digest(stream, "sha256").hexdigest()


def macbook_process(config: Deployment, *, watch: bool) -> subprocess.CompletedProcess[bytes]:
  """Run the mirror on the MacBook using its own Infisical login."""
  prefix = "live/lancedb" if watch else "store/tables"
  root = f"s3://{config.bucket}/{prefix}"
  command = [
    "infisical",
    "run",
    "--silent",
    "--domain",
    config.vault,
    "--projectId",
    config.project,
    "--env",
    "prod",
    "--",
    "uv",
    "run",
    "--no-project",
    "--with",
    "pylance==15.0.0",
    "python",
    "-",
    "data/store/lancedb",
    root,
    config.endpoint,
  ]
  if watch:
    command.append("--watch")
  remote = "cd ~/Projects/ccvps/agavus && exec " + shlex.join(command)
  with Path(lance_mirror.__file__).open("rb") as program:
    return subprocess.run(
      [
        "ssh",
        "-T",
        "-oBatchMode=yes",
        "-oServerAliveInterval=15",
        "-oServerAliveCountMax=3",
        "macbook",
        remote,
      ],
      stdin=program,
      stdout=None if watch else subprocess.PIPE,
      check=True,
    )


def macbook_tables(config: Deployment) -> dict[str, str]:
  """Read the verified immutable catalog from the MacBook."""
  root = f"s3://{config.bucket}/store/tables"
  tables = json.loads(macbook_process(config, watch=False).stdout)
  if (
    not isinstance(tables, dict)
    or not tables
    or not all(
      isinstance(uri, str) and uri.startswith(root + "/") and uri.endswith(f"/{name}.lance")
      for name, uri in tables.items()
    )
  ):
    raise ValueError("Invalid table catalog from the MacBook")
  return dict(tables)


def mirror_sqlite(
  data: Path, work: Path, remote: fs.S3FileSystem, config: Deployment
) -> dict[str, str]:
  """Upload the independently restorable unified SQLite snapshot from the Mac mini."""
  snapshot = work / "agathe.db"
  digest = sqlite_snapshot(store_path(data), snapshot)
  key = f"{config.bucket}/store/sqlite/{digest}/agathe.db.gz"
  compressed = work / "agathe.db.gz"
  with (
    snapshot.open("rb") as src,
    gzip.GzipFile(str(compressed), "wb", compresslevel=1, mtime=0) as dst,
  ):
    shutil.copyfileobj(src, dst)
  # RustFS can return 403 for HEAD on an absent key with the bucket-scoped credential.
  directory = fs.FileSelector(key.rsplit("/", 1)[0], allow_not_found=True)
  present = {info.path: info.size for info in remote.get_file_info(directory)}
  if present.get(key) != compressed.stat().st_size:
    fs.copy_files(str(compressed), key, destination_filesystem=remote, use_threads=False)
    if remote.get_file_info(key).size != compressed.stat().st_size:
      raise ValueError("Incomplete SQLite upload")
  return {"uri": f"s3://{key}", "sha256": digest}


def sync(data: Path, work: Path, config: Deployment) -> None:
  """Publish the catalog after both source hosts have supplied their snapshots."""
  remote = fs.S3FileSystem(
    region="us-east-1", endpoint_override=config.endpoint, background_writes=False
  )
  sqlite = mirror_sqlite(data, work, remote, config)
  tables = macbook_tables(config)
  catalog = {"sqlite": sqlite, "tables": tables}
  current = f"{config.bucket}/store/current.json"
  body = (json.dumps(catalog, indent=2, sort_keys=True) + "\n").encode()
  with remote.open_output_stream(current) as out:
    out.write(body)
  with remote.open_input_stream(current) as check:
    if check.read() != body:
      raise ValueError("Catalog read-back failed")
  print(f"Verified SQLite and {len(tables)} Lance tables in store/current.json")


def main() -> None:
  """Serialize manual and scheduled syncs on the authoritative host."""
  config = Deployment(*sys.argv[1:5])
  if sys.argv[5:] == ["--watch-lance"]:
    macbook_process(config, watch=True)
    return
  data = load_settings().data_dir.resolve()
  with store_path(data).parent.joinpath(".rustfs-sync.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    with TemporaryDirectory(prefix="agathe-sync-") as folder:
      sync(data, Path(folder), config)


if __name__ == "__main__":
  main()
