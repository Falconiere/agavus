"""Publish a self-contained clone of one committed Lance table revision."""

import hashlib
import json
import sys
from pathlib import Path

import lance


def mirror_table(source: Path, root: str, storage_options: dict[str, str]) -> str:
  """Reuse an immutable clone after checking its schema, row count and indices."""
  table = lance.dataset(str(source))
  version = table.version
  versions = source / "_versions"
  manifest = versions / f"{(1 << 64) - 1 - version:020d}.manifest"
  if not manifest.exists():
    manifest = versions / f"{version}.manifest"
  digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
  uri = f"{root}/{digest}/{source.name}"
  try:
    copy = lance.dataset(uri, storage_options=storage_options)
  except ValueError as exc:
    if "was not found" not in str(exc):
      raise
    copy = table.deep_clone(uri, version, storage_options=storage_options)
  if (
    copy.schema != table.schema
    or copy.count_rows() != table.count_rows()
    or {i.name for i in copy.describe_indices()} != {i.name for i in table.describe_indices()}
  ):
    raise ValueError(f"Lance clone failed verification for {source.name}")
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
