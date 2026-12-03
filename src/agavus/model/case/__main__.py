"""`uv run python -m agavus.model.case <command>` — the owner's case, redacted, for exam and
training. Commands: prepare, detect, situations, answers, defense, index.

Everything is written under `<data_dir>/lab/case/` (gitignored); nothing is sent anywhere.
"""

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path

from agavus.config.settings import load_settings
from agavus.model.baseline_set import case_exam, chat_hits
from agavus.model.cache_pool import Pool
from agavus.model.case import answers, defense, names, redact, roles, situations, sources
from agavus.model.dialogues.review_batch import call
from agavus.retrieve import research

FOLDER = Path("lab/case")
MIN_CHUNK = 800  # characters; shorter chunks are mostly headers and link lists


def prepare(case: Path, out: Path) -> int:
  """Refresh the role map, redact the allowlisted notes and report counts (never content)."""
  roles_file = out / "roles.json"
  counts = roles.write_map(case / sources.VAULT, roles_file)
  kept, dropped = sources.chunks(case, redact.load(roles_file))
  out.mkdir(parents=True, exist_ok=True)
  with (out / "chunks.jsonl").open("w", encoding="utf-8") as handle:
    for chunk in kept:
      handle.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
  characters = sum(len(chunk.text) for chunk in kept)
  print(f"Role map: {sum(counts.values())} names -> {len(counts)} roles ({roles_file})")
  print(f"Kept {len(kept)} redacted chunks ({characters:,} characters) -> {out / 'chunks.jsonl'}")
  print(f"Dropped by the leak gate: {dropped or 'none'}")
  return 0


def detect(out: Path, url: str, model: str) -> int:
  """Ask the local model for unknown people in the redacted chunks and add them to the map."""
  texts = [json.loads(line)["text"] for line in (out / "chunks.jsonl").open(encoding="utf-8")]

  def report(index: int, total: int) -> None:
    print(f"\rlocal name check: batch {index}/{total}", end="", flush=True)

  found = names.detect(texts, names.local_model(url, model), out / "names-cache.jsonl", report)
  roles_file = out / "roles.json"
  document = json.loads(roles_file.read_text(encoding="utf-8"))
  known = {**document.get("generated", {}), **document.get("extra", {})}
  document["detected"] = {name: label for name, label in found.items() if name not in known}
  roles_file.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")
  print(f"\nAdded {len(document['detected'])} locally detected names; run prepare again")
  return 0


def generate(out: Path, limit: int, only: str | None = None) -> int:
  """Situations from the first `limit` substantial chunks, optionally of one split ('exam' or
  'train'); cached, so a rerun continues. situations.jsonl always gathers every cached chunk."""
  rows = [json.loads(line) for line in (out / "chunks.jsonl").open(encoding="utf-8")]
  items = [
    situations.Item(id=row["id"], note=row["note"], text=row["text"])
    for row in rows
    if len(row["text"]) >= MIN_CHUNK and only in (None, situations.split(row["note"]))
  ][:limit]
  redactor = redact.load(out / "roles.json")

  def report(progress: str) -> None:
    print(f"\rsituations: {progress}", end="", flush=True)

  kept = situations.run(items, out / "situations", call, redactor, report)
  with (out / "situations.jsonl").open("w", encoding="utf-8") as handle:
    for situation in kept:
      handle.write(json.dumps(situation, ensure_ascii=False) + "\n")
  exam = sum(1 for s in kept if s["split"] == "exam")
  questions = sum(len(s["perguntas"]) for s in kept if isinstance(s["perguntas"], list))
  print(f"\nAccepted {len(kept)} situations ({questions} questions; {exam} in the exam split)")
  return 0


def _written(target: Path, dialogues: list[dict[str, object]]) -> Path:
  """`target` rewritten with one kept dialogue per line."""
  target.write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in dialogues), "utf-8")
  return target


def answer(data: Path, out: Path, limit: int) -> int:
  """Teacher answers to the first `limit` training-side case questions (cached)."""
  with (out / "situations.jsonl").open(encoding="utf-8") as stream:
    items = case_exam((json.loads(line) for line in stream), "train")[:limit]

  def report(progress: str) -> None:
    print(f"\rcase answers: {progress}", end="", flush=True)

  pool = Pool(out / answers.FOLDER, report, answers.WORKERS)
  kept = answers.run(items, pool, call, chat_hits(data), answers.PLAIN)
  target = _written(out / f"{answers.FOLDER}.jsonl", kept)
  print(f"\nKept {len(kept)} of {len(items)} answered questions -> {target}")
  return 0


def defend(data: Path, out: Path) -> int:
  """Defence questions and answers for every training-side situation (cached)."""
  with (out / "situations.jsonl").open(encoding="utf-8") as stream:
    rows = defense.situations(json.loads(line) for line in stream)

  def report(progress: str) -> None:
    print(f"\rdefence dialogues: {progress}", end="", flush=True)

  kept = defense.run(rows, out / defense.FOLDER, call, chat_hits(data), report)
  target = _written(out / f"{defense.FOLDER}.jsonl", kept)
  print(f"\nKept {len(kept)} defence dialogues from {len(rows)} situations -> {target}")
  return 0


CREDIT = "Processo privado do proprietário, redigido (nomes e identificadores substituídos)"


def passages(rows: list[dict[str, str]]) -> list[research.Passage]:
  """Research-index passages: hashed note and chunk ids as origin, never a file name."""
  return [
    research.Passage(
      kind="case", origin=f"caso:{row['note']}#{row['id']}", text=row["text"], credit=CREDIT
    )
    for row in rows
  ]


def index(data: Path, out: Path) -> int:
  """Embed the redacted chunks into the unified store's research index (kind `case`)."""
  rows = [json.loads(line) for line in (out / "chunks.jsonl").open(encoding="utf-8")]
  research.index_all(data, passages(rows), "case")
  tags = {f"caso:{row['note']}": ["fonte:caso", f"tipo:{row['kind']}"] for row in rows}
  research.tag_documents(data, "case", tags)
  return 0


def main(argv: Sequence[str] | None = None) -> int:
  parser = argparse.ArgumentParser(prog="python -m agavus.model.case", description=__doc__)
  parser.add_argument(
    "command", choices=["prepare", "detect", "situations", "answers", "defense", "index"]
  )
  parser.add_argument("--url", default="http://127.0.0.1:8085/v1", help="local model server")
  parser.add_argument("--model", default="", help="model id served there (detect)")
  parser.add_argument(
    "--limit", type=int, default=30, help="chunks (situations) or questions (answers)"
  )
  parser.add_argument("--split", choices=["exam", "train"], help="only this split (situations)")
  args = parser.parse_args(argv)
  settings = load_settings()
  if settings.case_dir is None:
    print("Set AGAVUS_CASE_DIR to the private case repository", file=sys.stderr)
    return 2
  data, case = settings.data_dir, settings.case_dir
  out = data / FOLDER
  commands: dict[str, Callable[[], int]] = {
    "detect": lambda: detect(out, args.url, args.model),
    "situations": lambda: generate(out, args.limit, args.split),
    "answers": lambda: answer(data, out, args.limit),
    "defense": lambda: defend(data, out),
    "index": lambda: index(data, out),
    "prepare": lambda: prepare(case, out),
  }
  return commands[args.command]()


if __name__ == "__main__":
  sys.exit(main())
