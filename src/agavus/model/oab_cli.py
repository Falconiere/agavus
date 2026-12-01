"""`uv run python -m agavus.model.oab_cli fetch|extract|index|dialogues` — OAB exams for Agathe.

fetch: the 2010-2018 dataset; extract: FGV PDF pages with held-out flags; index: embed the
training side in the unified store (kind `oab`); dialogues: verified, explained training rows.
"""

import argparse
import hashlib
import json
import sqlite3
import sys
import threading
from collections.abc import Callable
from pathlib import Path

import httpx

from agavus.config.settings import load_settings
from agavus.corpus.anonymize import contains_personal_data
from agavus.model import oab_dialogues
from agavus.model.dialogues.review_batch import call
from agavus.model.oab import (
  FOLDER,
  SOURCES,
  extract,
  fetch,
  passages,
  pdf_pages,
  questions,
  trainable,
)
from agavus.retrieve import research
from agavus.retrieve.encoder import load_encoder


def statute_retriever(data: Path) -> Callable[[str], list[str]]:
  """Closest statute passages from the unified store; one locked read-only connection."""
  encoder = load_encoder(data)
  if encoder is None:
    raise ValueError("Local multilingual encoder unavailable")
  path = (data / "store/agathe.db").resolve()
  db = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=60, check_same_thread=False)
  lock = threading.Lock()

  def retrieve(question: str) -> list[str]:
    with lock:
      found = research.nearest(db, encoder, question[:2000], kinds=("statute",), limit=3)
    return [f"{p.origin}: {p.text[:1200]}" for p in found]

  return retrieve


def build_dialogues(data: Path, limit: int) -> int:
  """Verified, explained dialogues for the first `limit` training questions (cached)."""
  folder = data / FOLDER
  items = [q for q in questions(folder / "oab_exams.jsonl") if trainable(q)][:limit]

  def report(progress: str) -> None:
    print(f"\rOAB dialogues: {progress}", end="", flush=True)

  kept = oab_dialogues.run(items, folder / "dialogues", call, statute_retriever(data), report)
  out = folder / "oab-dialogues.jsonl"
  out.write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in kept), encoding="utf-8")
  print(f"\nKept {len(kept)} verified dialogues -> {out}")
  return 0


def add_pdf(data: Path, source: Path, credit: str, kind: str = "oab") -> int:
  """Copy one owner-supplied PDF in (raw kept, SHA-256 recorded), then embed its pages."""
  folder = data / FOLDER / "extra"
  folder.mkdir(parents=True, exist_ok=True)
  raw = source.read_bytes()
  digest = hashlib.sha256(raw).hexdigest()
  target = folder / f"{digest[:12]}-{source.name}"
  target.write_bytes(raw)
  entry = {"file": target.name, "sha256": digest, "bytes": len(raw), "credit": credit, "kind": kind}
  with (folder / "manifest.jsonl").open("a", encoding="utf-8") as manifest:
    manifest.write(json.dumps(entry, ensure_ascii=False) + "\n")
  found = [
    research.Passage(kind=kind, origin=f"extra:{target.name}#p{page}", text=text, credit=credit)
    for page, text in enumerate(pdf_pages(target), 1)
    if text and not contains_personal_data(text)
  ]
  research.index_all(data, found, kind)
  return 0


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(prog="python -m agavus.model.oab_cli", description=__doc__)
  parser.add_argument("command", choices=["fetch", "extract", "index", "dialogues", "add"])
  parser.add_argument("--limit", type=int, default=100, help="questions to process (dialogues)")
  parser.add_argument("--pdf", type=Path, help="PDF to add (add)")
  parser.add_argument("--credit", default="", help="author, publisher and license (add)")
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
    return add_pdf(data, args.pdf, args.credit, args.kind)
  if args.command == "dialogues":
    return build_dialogues(data, args.limit)
  if args.command == "fetch":
    with httpx.Client(trust_env=False) as client:
      print(f"oab_exams: {fetch(SOURCES['oab_exams'], exams, client)} rows -> {exams}")
  elif args.command == "extract":
    kept, held = extract(folder / "fgv", pages)
    print(f"FGV PDFs: {kept} for training, {held} held out for evaluation -> {pages}")
  else:
    research.index_all(data, passages(pages, exams), "oab")
  return 0


if __name__ == "__main__":
  sys.exit(main())
