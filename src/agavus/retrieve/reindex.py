"""Re-embed the research index from its sources with the configured encoder (Qwen3 or e5).

  current        passages already indexed under e5 (case, OAB, owner PDFs, publications and
                 the curated statutes), rebuilt whole from their fragments and embedded again;
                 the curated statutes stay because the Planalto store misses core family and
                 Maria da Penha articles
  statutes       all Planalto articles in the unified store (`articles` table)
  withheld       only the Planalto articles the training leak check withholds
  dialogues      mirror the dialogue pool's accepted legal dialogues (new added, revoked removed)
  export-court   every anonymized DJEN decision (residual contacts blanked) -> JSONL for the GPU
  export-statutes  every distinct Planalto article -> JSONL for the GPU
  box-embed      on the rented GPU: embed an exported JSONL into a LanceDB folder there
  import-box     merge that folder (downloaded) into the local table
  import-vectors  merge GPU vectors only (parquet: kind, origin, fp16 vector) with the texts of
                 the JSONL they were embedded from, when the box's link is too slow for tables
  watch-box      on this Mac: mirror a GPU job's progress and cost into the dashboard (--job)

Every path goes through `research.put`, so attribution, the privacy scan and conflict checks
are the same everywhere. Reruns skip what is already embedded.
"""

import argparse
import json
import shlex
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import closing
from itertools import batched, islice
from pathlib import Path

import lancedb
import numpy as np
import pyarrow.parquet as pq

from agavus.config.settings import load_settings
from agavus.corpus.anonymize import contains_personal_data, strip_personal_data
from agavus.corpus.statutes import STATUTES
from agavus.gpu import provider
from agavus.gpu.box import BoxError, box_at
from agavus.gpu.provider import ProviderError
from agavus.retrieve import research
from agavus.retrieve.dialogue_sync import sync_dialogues
from agavus.retrieve.encoder import IndexEncoder
from agavus.retrieve.research import FRAGMENT, Passage
from agavus.status.jobs import Job, Meter

# Dashboard titles and plain-language explanations (python -m agavus.status).
JOBS = {
  "current": (
    "Re-embed your documents",
    "Your case, OAB exams, PDFs and publications are turned into vectors (numbers that capture "
    "meaning) by the new Qwen3 model, so Agathe finds them by meaning, not only by words.",
  ),
  "statutes": (
    "Re-embed every federal law article",
    "Each Planalto article becomes a Qwen3 vector, so a question finds the right article even "
    "when it uses different words.",
  ),
  "withheld": (
    "Embed the law articles kept out of training",
    "Articles the training leak check sets aside (they quote the exam statutes) still answer "
    "questions; each becomes a Qwen3 vector so the chat can find them by meaning.",
  ),
  "court": (
    "Embed court decisions on the GPU",
    "The anonymized DJEN decisions are turned into Qwen3 vectors on the rented GPU, about ten "
    "times faster than this Mac; the result is then copied back and merged.",
  ),
}
E5_TABLE = "passages"
type Row = dict[str, object]
# Written by the lab's Planalto crawl (agavus.model.planalto), which the product may not import.
WITHHELD = Path("lab/text/planalto/withheld")
COURT_CREDIT = "DJEN/CNJ: decisão publicada, anonimizada na ingestão (texto do corpus local)"


def current(data: Path) -> Iterator[Passage]:
  """Whole passages from the e5 table: fragments are re-joined in order (no character lost)."""
  table = lancedb.connect(str(data / research.FOLDER)).open_table(E5_TABLE)
  rows = (
    table.search()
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


def withheld(data: Path) -> Iterator[dict[str, str]]:
  """Planalto articles the training leak check sets aside: url, origin_ref and text."""
  for path in sorted((data / WITHHELD).rglob("*.jsonl")):
    with path.open(encoding="utf-8") as lines:
      yield from (json.loads(line) for line in lines if line.strip())


def statutes(data: Path, *, only_withheld: bool = False) -> Iterator[Passage]:
  """Every distinct Planalto article (the store holds many repeated copies of the same law),
  cited by law name and article, or by its source reference when two laws share a name.

  The articles the leak check withholds from training join too, except the domain statutes'
  own (the curated rows already hold those). `only_withheld` yields just those, so adding them
  does not walk the whole store (a full pass embeds about 5 articles a second on the Mac)."""
  query = (
    "SELECT origin_ref, name, url, text FROM articles"
    " WHERE id IN (SELECT MIN(id) FROM articles GROUP BY origin_ref) ORDER BY id"
  )
  with closing(research.read_store(data)) as db:
    rows = db.execute(query).fetchall()
    names = dict(db.execute("SELECT url, name FROM articles GROUP BY url").fetchall())
  domain = {ref.url for ref in STATUTES}
  aside = [
    (row["origin_ref"], names.get(row["url"], row["url"]), row["url"], row["text"])
    for row in withheld(data)
    if row["url"] not in domain
  ]
  rows += aside
  wanted = {ref for ref, _, _, _ in aside} if only_withheld else None
  cites = [f"{name}, {ref.split(', ', 1)[1]}" if ", " in ref else ref for ref, name, _, _ in rows]
  shared = {cite for cite, many in Counter(cites).items() if many > 1}
  for (ref, _, url, text), cite in zip(rows, cites, strict=True):
    if wanted is not None and ref not in wanted:
      continue
    if text and text.strip() and not contains_personal_data(text):
      origin = ref if cite in shared else cite
      yield Passage("statute", origin, text, f"Planalto: {url}", ("fonte:planalto",))


def export_court(data: Path, target: Path) -> int:
  """Every anonymized DJEN decision as JSONL passages; residual contacts are blanked."""
  count = 0
  with (
    closing(research.read_store(data)) as db,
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
  """On the GPU: embed exported passages into a LanceDB folder; writes progress and resumes
  after the last finished batch. Passages failing the privacy scan are skipped and counted."""
  table = research.open_table(folder, encoder.version, encoder.dimension)
  progress = folder / "progress.json"
  state = json.loads(progress.read_text(encoding="utf-8")) if progress.exists() else {}
  done, rejected = int(state.get("done", 0)), int(state.get("rejected", 0))
  with source.open(encoding="utf-8") as stream:
    for number, lines in enumerate(batched(islice(stream, done, None), 256), 1):
      rows = [json.loads(line) for line in lines]
      batch = [Passage(**{**r, "labels": tuple(r["labels"])}) for r in rows]
      kept = [p for p in batch if not contains_personal_data(p.text)]
      rejected += len(batch) - len(kept)
      research.put(table, encoder, kept, check=False)  # resume is by line, not by lookup
      done += len(batch)
      progress.write_text(json.dumps({"done": done, "rejected": rejected}), encoding="utf-8")
      if number % 50 == 0:
        table.optimize()  # merge the small per-batch fragments
  final = {"done": done, "rejected": rejected, "finished": True}
  progress.write_text(json.dumps(final), encoding="utf-8")
  return done


def export_statutes(data: Path, target: Path) -> int:
  """Every distinct Planalto article as JSONL passages for the GPU."""
  count = 0
  with target.open("w", encoding="utf-8") as out:
    for p in statutes(data):
      row = {"kind": p.kind, "origin": p.origin, "text": p.text, "credit": p.credit}
      out.write(json.dumps({**row, "labels": list(p.labels)}, ensure_ascii=False) + "\n")
      count += 1
  return count


def _merge(
  data: Path, encoder: IndexEncoder, pick: Callable[[set[tuple[str, str]]], list[Row]]
) -> int:
  """Add the rows `pick` chooses, given the (kind, source) pairs the local table holds."""
  with research.writable(data, encoder) as local:
    rows = local.search().select(["kind", "root"]).limit(10_000_000).to_list()
    fresh = pick({(str(row["kind"]), str(row["root"])) for row in rows})
    for start in range(0, len(fresh), 5000):
      local.add(fresh[start : start + 5000])
  return len(fresh)


def import_box(data: Path, folder: Path, encoder: IndexEncoder) -> int:
  """Merge a downloaded box folder into the local table (only sources not held yet)."""
  remote = research.open_table(folder, encoder.version, encoder.dimension)

  def pick(held: set[tuple[str, str]]) -> list[Row]:
    seen: set[tuple[str, str]] = set()  # a batch replayed after an interruption appears twice
    fresh: list[Row] = []
    for row in remote.search().limit(10_000_000).to_list():
      key = (str(row["kind"]), str(row["origin"]))
      if (str(row["kind"]), str(row["root"])) not in held and key not in seen:
        seen.add(key)
        fresh.append(row)
    return fresh

  return _merge(data, encoder, pick)


def import_vectors(data: Path, vectors: Path, source: Path, encoder: IndexEncoder) -> int:
  """Rebuild each passage's fragments here (same splitter as the GPU) and attach its vector;
  passages already held, failing the privacy scan or without a vector are skipped."""
  table = pq.read_table(vectors)
  kinds, origins = table["kind"].to_pylist(), table["origin"].to_pylist()
  keys = {key: i for i, key in enumerate(zip(kinds, origins, strict=True))}
  matrix = np.asarray(
    table["vector"].combine_chunks().values.to_numpy(zero_copy_only=False), dtype=np.float32
  ).reshape(table.num_rows, encoder.dimension)

  def pick(held: set[tuple[str, str]]) -> list[Row]:
    fresh: list[Row] = []
    with source.open(encoding="utf-8") as stream:
      for line in stream:
        r = json.loads(line)
        p = Passage(**{**r, "labels": tuple(r["labels"])})
        if (p.kind, p.origin) in held or contains_personal_data(p.text):
          continue
        parts = research.fragment_rows(p, encoder)
        if not all((p.kind, str(part["origin"])) in keys for part in parts):
          continue
        for part in parts:
          vector = matrix[keys[(p.kind, str(part["origin"]))]]
          part["vector"] = (vector / np.linalg.norm(vector)).tolist()  # fp16 -> unit length
        fresh += parts
    return fresh

  return _merge(data, encoder, pick)


def index_tracked(data: Path, command: str, source: list[Passage]) -> None:
  """Embed on this Mac while publishing progress to the dashboard."""
  title, explanation = JOBS[command]
  job = Job(f"embed-{command}", title, explanation, "mac", "passages", 0, len(source))
  meter = Meter(data, job)
  meter.update(0)
  try:
    research.index_all(data, source, command, meter.update)
  except Exception as error:
    meter.update(meter.job.done, state="failed", detail=f"{type(error).__name__}: {error}"[:300])
    raise
  meter.update(len(source), state="complete", detail="Embedded; text index rebuilt")


def watch_box(data: Path, instance: str, folder: str, total: int, job: str = "court") -> None:
  """Mirror a GPU job's progress.json and the machine's cost into the dashboard until done."""
  title, explanation = JOBS[job]
  unit = "decisions" if job == "court" else "passages"
  meter = Meter(data, Job(f"embed-{job}", title, explanation, "gpu", unit, 0, total))
  box, cost, tick = None, None, 0
  while True:
    try:
      if box is None:
        found = provider.machine(instance)
        box = box_at(found.host, found.port, found.user)
      state = json.loads(box.run(f"cat {shlex.quote(folder)}/progress.json", timeout=30))
      if tick % 6 == 0:
        cost = provider.usage(instance)[0]
      finished = bool(state.get("finished"))
      detail = f"{state.get('rejected', 0)} {unit} left out by the privacy check"
      meter.update(
        int(state.get("done", 0)),
        state="complete" if finished else "running",
        detail=detail,
        cost_brl=cost,
      )
      if finished:
        return
    except (BoxError, ProviderError, ValueError) as error:
      box = None  # the address can change; look it up again next time
      meter.update(meter.job.done, detail=f"Cannot reach the GPU right now: {error}"[:300])
    tick += 1
    time.sleep(10)


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(prog="python -m agavus.retrieve.reindex", description=__doc__)
  parser.add_argument("command", choices=[*COMMANDS])
  parser.add_argument("--file", type=Path, help="JSONL to write or read")
  parser.add_argument("--folder", type=Path, help="LanceDB folder on the GPU or downloaded")
  parser.add_argument("--vectors", type=Path, help="parquet of GPU vectors (import-vectors)")
  parser.add_argument("--instance", help="GPU Brasil instance id (watch-box)")
  parser.add_argument("--total", type=int, default=0, help="items the GPU job holds (watch-box)")
  parser.add_argument("--job", choices=["court", "statutes"], default="court", help="(watch-box)")
  args = parser.parse_args(argv)
  data = load_settings().data_dir
  if args.command in ("export-court", "export-statutes"):
    export = export_court if args.command == "export-court" else export_statutes
    print(f"exported {export(data, args.file)} passages -> {args.file}")
    return 0
  if args.command == "watch-box":
    watch_box(data, args.instance, str(args.folder), args.total, args.job)
    return 0
  encoder = research.index_encoder(data)
  if encoder is None:
    print("research encoder unavailable", file=sys.stderr)
    return 1
  if args.command == "box-embed":
    print(f"embedded {box_embed(args.file, args.folder, encoder)} decisions")
  elif args.command == "dialogues":
    added, removed = sync_dialogues(data, encoder)
    print(f"dialogues: {added} added, {removed} removed")
  elif args.command == "import-box":
    print(f"merged {import_box(data, args.folder, encoder)} rows")
  elif args.command == "import-vectors":
    print(f"merged {import_vectors(data, args.vectors, args.file, encoder)} rows")
  else:
    if args.command == "current":
      source = current(data)
    else:
      source = statutes(data, only_withheld=args.command == "withheld")
    index_tracked(data, args.command, list(source))
  return 0


COMMANDS = (
  "current",
  "statutes",
  "withheld",
  "dialogues",
  "export-court",
  "export-statutes",
  "box-embed",
  "import-box",
  "import-vectors",
  "watch-box",
)

if __name__ == "__main__":
  sys.exit(main())
