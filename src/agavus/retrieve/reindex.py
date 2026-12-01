"""Re-embed the research index from its sources with the configured encoder (Qwen3 or e5).

  current        passages already indexed under e5 (case, OAB, owner PDFs, publications…),
                 rebuilt whole from their fragments and embedded again; curated statute rows are
                 skipped because `statutes` covers every federal article
  statutes       all Planalto articles in the unified store (`articles` table)
  export-court   every anonymized DJEN decision (residual contacts blanked) -> JSONL for the GPU
  box-embed      on the rented GPU: embed an exported JSONL into a LanceDB folder there
  import-court   merge that folder (downloaded) into the local table

Every path goes through `research.put`, so attribution, the privacy scan and conflict checks
are the same everywhere. Reruns skip what is already embedded.
"""

import argparse
import json
import sqlite3
import sys
from collections.abc import Iterator
from contextlib import closing
from itertools import batched
from pathlib import Path

import lancedb

from agavus.config.settings import load_settings
from agavus.corpus.anonymize import contains_personal_data, strip_personal_data
from agavus.retrieve import research
from agavus.retrieve.encoder import IndexEncoder
from agavus.retrieve.research import FRAGMENT, Passage

E5_TABLE = "passages"
COURT_CREDIT = "DJEN/CNJ: decisão publicada, anonimizada na ingestão (texto do corpus local)"


def current(data: Path) -> Iterator[Passage]:
  """Whole passages from the e5 table: fragments are re-joined in order (no character lost)."""
  table = lancedb.connect(str(data / research.FOLDER)).open_table(E5_TABLE)
  rows = (
    table.search()
    .where("kind != 'statute'")
    .select(["kind", "root", "origin", "credit", "text", "labels"])
    .limit(10_000_000)
    .to_list()
  )
  roots: dict[tuple[str, str], list[dict[str, object]]] = {}
  for row in rows:
    roots.setdefault((str(row["kind"]), str(row["root"])), []).append(row)
  for (kind, root), parts in sorted(roots.items()):
    parts.sort(key=lambda part: _fragment(str(part["origin"])))
    stored = parts[0]["labels"]
    labels = tuple(str(label) for label in stored) if isinstance(stored, list) else ()
    text = "".join(str(part["text"]) for part in parts)
    yield Passage(kind, root, text, str(parts[0]["credit"]), labels)


def _fragment(origin: str) -> int:
  return int(origin.split(FRAGMENT, 1)[1].split("/", maxsplit=1)[0]) if FRAGMENT in origin else 0


def statutes(data: Path) -> Iterator[Passage]:
  """Every Planalto article, cited by law name and article number, credited to its URL."""
  path = (data / "store/agathe.db").resolve()
  with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
    for name, number, url, text in db.execute(
      "SELECT name, number, url, text FROM articles ORDER BY id"
    ):
      if text and text.strip() and not contains_personal_data(text):
        origin = f"{name}, art. {number}"
        labels = ("fonte:planalto",)
        yield Passage("statute", origin, text, f"Planalto: {url}", labels)


def export_court(data: Path, target: Path) -> int:
  """Every anonymized DJEN decision as JSONL passages; residual contacts are blanked."""
  path = (data / "store/agathe.db").resolve()
  count = 0
  with (
    closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db,
    target.open("w", encoding="utf-8") as out,
  ):
    for origin, raw, label in db.execute(
      "SELECT origin_ref, text, domain_label FROM texts WHERE source = 'djen' ORDER BY id"
    ):
      if not raw or not raw.strip():
        continue
      text = strip_personal_data(raw)  # blank residual contacts instead of dropping decisions
      labels = ["fonte:djen", *([f"area:{label.lower()}"] if label else [])]
      row = {"kind": "court", "origin": origin, "text": text, "credit": COURT_CREDIT}
      out.write(json.dumps({**row, "labels": labels}, ensure_ascii=False) + "\n")
      count += 1
  return count


def box_embed(source: Path, folder: Path, encoder: IndexEncoder) -> int:
  """On the GPU: embed exported passages into a LanceDB folder, resumable; writes progress."""
  table = research.open_table(folder, encoder.version, encoder.dimension)
  progress = folder / "progress.json"
  done = rejected = 0
  with source.open(encoding="utf-8") as stream:
    for lines in batched(stream, 256):
      batch = [Passage(**{**r, "labels": tuple(r["labels"])}) for r in map(json.loads, lines)]
      try:
        research.put(table, encoder, batch)
      except ValueError:  # one bad passage must not stop the run: retry one by one
        for passage in batch:
          try:
            research.put(table, encoder, [passage])
          except ValueError as error:
            rejected += 1
            print(f"rejected {passage.origin[:80]}: {error}", flush=True)
      done += len(batch)
      progress.write_text(json.dumps({"done": done, "rejected": rejected}), encoding="utf-8")
  final = {"done": done, "rejected": rejected, "finished": True}
  progress.write_text(json.dumps(final), encoding="utf-8")
  return done


def import_court(data: Path, folder: Path, encoder: IndexEncoder) -> int:
  """Merge a downloaded box folder into the local table (only roots not held yet)."""
  remote = research.open_table(folder, encoder.version, encoder.dimension)
  with research.writable(data, encoder) as local:
    held = {
      str(row["root"])
      for row in local.search().where("kind = 'court'").select(["root"]).limit(10_000_000).to_list()
    }
    fresh = [
      row for row in remote.search().limit(10_000_000).to_list() if str(row["root"]) not in held
    ]
    for start in range(0, len(fresh), 5000):
      local.add(fresh[start : start + 5000])
  return len(fresh)


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(prog="python -m agavus.retrieve.reindex", description=__doc__)
  parser.add_argument(
    "command", choices=["current", "statutes", "export-court", "box-embed", "import-court"]
  )
  parser.add_argument("--file", type=Path, help="JSONL to write or read")
  parser.add_argument("--folder", type=Path, help="LanceDB folder on the GPU or downloaded")
  args = parser.parse_args(argv)
  data = load_settings().data_dir
  if args.command == "export-court":
    print(f"exported {export_court(data, args.file)} decisions -> {args.file}")
    return 0
  encoder = research.index_encoder(data)
  if encoder is None:
    print("research encoder unavailable", file=sys.stderr)
    return 1
  if args.command == "box-embed":
    print(f"embedded {box_embed(args.file, args.folder, encoder)} decisions")
  elif args.command == "import-court":
    print(f"merged {import_court(data, args.folder, encoder)} court rows")
  else:
    source = current(data) if args.command == "current" else statutes(data)
    research.index_all(data, source, args.command)
  return 0


if __name__ == "__main__":
  sys.exit(main())
