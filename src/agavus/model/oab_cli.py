"""`uv run python -m agavus.model.oab_cli fetch|extract|index|dialogues|defer` — OAB for Agathe.

fetch: the 2010-2018 dataset; extract: FGV PDF pages with held-out flags; index: embed the
training side in the unified store (kind `oab`); dialogues: verified, explained training rows;
defer: RAFT rows that cite the needed article or defer without it (`oab_defer`, OpenRouter).
"""

import argparse
import hashlib
import json
import sys
import threading
from collections.abc import Callable
from pathlib import Path

import httpx

from agavus.config.settings import load_settings
from agavus.model import oab_defer, oab_dialogues, openrouter
from agavus.model.baseline_set import chat_hits
from agavus.model.cache_pool import Pool
from agavus.model.dialogues.review_batch import call
from agavus.model.named_search import NamedSearch
from agavus.model.oab import (
  FOLDER,
  SOURCES,
  clean_page,
  extract,
  fetch,
  labels,
  passages,
  pdf_pages,
  questions,
  trainable,
)
from agavus.retrieve import research


def statute_retriever(data: Path) -> Callable[[str], list[str]]:
  """Closest statute passages from the unified store (hybrid search), one lock for threads."""
  encoder = research.index_encoder(data)
  if encoder is None:
    raise ValueError("Local multilingual encoder unavailable")
  table = research.encoder_table(data, encoder)
  lock = threading.Lock()

  def retrieve(question: str) -> list[str]:
    with lock:
      found = research.nearest(table, encoder, question[:2000], research.Scope(kinds=("statute",)))
    return [f"{p.origin}: {p.text[:1200]}" for p in found]

  return retrieve


def build_dialogues(data: Path, limit: int) -> int:
  """Verified, explained dialogues for the first `limit` training questions (cached)."""
  folder = data / FOLDER
  items = [q for q in questions(folder / "oab_exams.jsonl") if trainable(q)][:limit]

  def report(progress: str) -> None:
    print(f"\rOAB dialogues: {progress}", end="", flush=True)

  kept = oab_dialogues.run(items, folder / "dialogues", call, statute_retriever(data), report)
  out = _written(folder / "oab-dialogues.jsonl", kept)
  print(f"\nKept {len(kept)} verified dialogues -> {out}")
  return 0


def _written(out: Path, rows: list[dict[str, object]]) -> Path:
  out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
  return out


def build_defer(data: Path, limit: int) -> int:
  """RAFT rows for the first `limit` training-side questions, written then multiple choice."""
  folder = data / FOLDER
  with (folder / "fgv-pages.jsonl").open(encoding="utf-8") as stream:
    pages = [json.loads(line) for line in stream]
  items = oab_defer.written_items(pages) + oab_defer.choice_items(
    questions(folder / "oab_exams.jsonl")
  )
  search = NamedSearch(data, chat_hits(data), data / "lab/named-search")

  def report(progress: str) -> None:
    print(f"\rOAB defer rows: {progress}", end="", flush=True)

  pool = Pool(folder / "defer", report, oab_defer.WORKERS)
  records = oab_defer.run(items[:limit], pool, call, oab_defer.retriever(search))
  out = _written(folder / "oab-defer.jsonl", oab_defer.dialogues(records))
  print()
  for reason, count in sorted(oab_defer.tally(records).items()):
    print(f"{reason:48} {count}")
  print(f"{len(oab_defer.dialogues(records))} rows -> {out}\n{openrouter.spent()}")
  return 0


def add_pdf(
  data: Path, source: Path, credit: str, kind: str = "oab", tags: tuple[str, ...] = ()
) -> int:
  """Copy one owner-supplied PDF in (raw kept, SHA-256 recorded), then embed its pages.

  Contact details in headers and footers (authors' emails, phones) are blanked first, so a page
  is only skipped when personal data remains; the counts are always printed. Rerunning the same
  file adds nothing twice.
  """
  folder = data / FOLDER / "extra"
  folder.mkdir(parents=True, exist_ok=True)
  raw = source.read_bytes()
  digest = hashlib.sha256(raw).hexdigest()
  prefix = f"{digest[:12]}-"
  target = folder / (source.name if source.name.startswith(prefix) else prefix + source.name)
  manifest = folder / "manifest.jsonl"
  known = manifest.read_text(encoding="utf-8") if manifest.is_file() else ""
  if digest not in known:
    target.write_bytes(raw)
    entry = {
      "file": target.name,
      "sha256": digest,
      "bytes": len(raw),
      "credit": credit,
      "kind": kind,
    }
    with manifest.open("a", encoding="utf-8") as handle:
      handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
  texts = [clean_page(text) for text in pdf_pages(target)]
  found = [
    research.Passage(kind=kind, origin=f"extra:{target.name}#p{page}", text=text, credit=credit)
    for page, text in enumerate(texts, 1)
    if text
  ]
  research.index_all(data, found, kind)
  research.tag_documents(data, kind, {f"extra:{target.name}": [*tags, f"fonte:{kind}"]})
  print(f"{target.name}: {len(found)} of {len(texts)} pages indexed, labels {list(tags)}")
  return 0 if found else 1


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(prog="python -m agavus.model.oab_cli", description=__doc__)
  parser.add_argument(
    "command", choices=["fetch", "extract", "index", "dialogues", "defer", "add", "label"]
  )
  parser.add_argument(
    "--limit", type=int, default=100, help="questions to process (dialogues, defer)"
  )
  parser.add_argument("--pdf", type=Path, help="PDF to add (add)")
  parser.add_argument("--credit", default="", help="author, publisher and license (add)")
  parser.add_argument(
    "--label", action="append", default=[], help="subject label, e.g. assunto:guarda (add, label)"
  )
  parser.add_argument("--file", help="an already added file name from the manifest (label)")
  parser.add_argument(
    "--kind",
    choices=["oab", "reference"],
    default="oab",
    help="legal material (oab) or non-legal background such as psychology (reference)",
  )
  args = parser.parse_args(argv)
  data = load_settings().data_dir
  folder = data / FOLDER
  exams, pages = folder / "oab_exams.jsonl", folder / "fgv-pages.jsonl"
  if args.command == "add":
    if args.pdf is None or not args.credit.strip():
      print("add needs --pdf and --credit", file=sys.stderr)
      return 2
    return add_pdf(data, args.pdf, args.credit, args.kind, tuple(args.label))
  if args.command == "label":
    if not args.file or not args.label:
      print("label needs --file and at least one --label", file=sys.stderr)
      return 2
    research.tag_documents(data, args.kind, {f"extra:{args.file}": list(args.label)})
    return 0
  builders = {"dialogues": build_dialogues, "defer": build_defer}
  if args.command in builders:
    return builders[args.command](data, args.limit)
  if args.command == "fetch":
    with httpx.Client(trust_env=False) as client:
      print(f"oab_exams: {fetch(SOURCES['oab_exams'], exams, client)} rows -> {exams}")
  elif args.command == "extract":
    kept, held = extract(folder / "fgv", pages)
    print(f"FGV PDFs: {kept} for training, {held} held out for evaluation -> {pages}")
  else:
    research.index_all(data, passages(pages, exams), "oab")
    research.tag_documents(data, "oab", labels(pages, exams))
  return 0


if __name__ == "__main__":
  sys.exit(main())
