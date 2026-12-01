"""Local passage retrieval in the unified store, with source-specific access and credits."""

import argparse
import hashlib
import heapq
import json
import sqlite3
from collections.abc import Iterable, Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from itertools import batched
from pathlib import Path

import numpy as np

from agavus.config.settings import load_settings
from agavus.corpus.anonymize import contains_personal_data
from agavus.retrieve.encoder import MODEL_VERSION, Encoder, OnnxEncoder, load_encoder

PUBLIC = ("statute", "publication")
# "case": the owner's redacted private case (agavus.model.case); "oab": bar-exam questions and
# official answers (agavus.model.oab). Both are only read when asked for.
KINDS = (*PUBLIC, "reference", "validation", "example", "asr-review", "case", "oab")


@dataclass(frozen=True)
class Passage:
  """One citable occurrence of a passage, including its source class."""

  kind: str
  origin: str
  text: str
  credit: str


def prepare(db: sqlite3.Connection) -> None:
  """Create the rebuildable research index inside the caller's unified store."""
  db.executescript("""
    CREATE TABLE IF NOT EXISTS rag_vectors (
      model TEXT NOT NULL, digest TEXT NOT NULL, text TEXT NOT NULL, vector BLOB NOT NULL,
      PRIMARY KEY(model,digest));
    CREATE TABLE IF NOT EXISTS rag_sources (
      kind TEXT NOT NULL, origin TEXT NOT NULL, credit TEXT NOT NULL,
      model TEXT NOT NULL,digest TEXT NOT NULL, PRIMARY KEY(kind,origin,model),
      FOREIGN KEY(model,digest) REFERENCES rag_vectors(model,digest));
    CREATE INDEX IF NOT EXISTS rag_by_vector ON rag_sources(model,digest,kind);
    CREATE TABLE IF NOT EXISTS rag_labels (
      kind TEXT NOT NULL, document TEXT NOT NULL, label TEXT NOT NULL,
      PRIMARY KEY(kind,document,label));
  """)


def document(origin: str) -> str:
  """The document a passage belongs to: its origin without the '#page' or '#part' suffix."""
  return origin.split("#", 1)[0]


def tag(db: sqlite3.Connection, kind: str, documents: Iterable[str], labels: Iterable[str]) -> None:
  """Label whole documents (e.g. 'assunto:guarda', 'perspectiva:neutra'); labels are lower case."""
  rows = [
    (kind, doc, label.strip().lower()) for doc in documents for label in labels if label.strip()
  ]
  db.executemany("INSERT OR IGNORE INTO rag_labels VALUES(?,?,?)", rows)
  db.commit()


def put(db: sqlite3.Connection, encoder: Encoder, passages: Sequence[Passage]) -> None:
  """Index a batch atomically. Identical text shares a vector across citations and reruns."""
  texts: dict[str, str] = {}
  groups = []
  for p in passages:
    if p.kind not in KINDS or not all(x.strip() for x in (p.origin, p.credit, p.text)):
      raise ValueError("invalid passage or missing source attribution")
    if contains_personal_data(p.text):
      raise ValueError("passage failed the residual privacy scan")
    pieces = encoder.passage_parts(p.text) if isinstance(encoder, OnnxEncoder) else [p.text]
    sources = []
    for i, text in enumerate(pieces, 1):
      digest = hashlib.sha256(text.encode()).hexdigest()
      texts[digest] = text
      origin = p.origin if len(pieces) == 1 else f"{p.origin} · fragmento {i}/{len(pieces)}"
      sources.append((origin, p.credit, digest))
    groups.append((p.kind, p.origin, sources))
  missing = [
    key
    for key in texts
    if db.execute(
      "SELECT 1 FROM rag_vectors WHERE model=? AND digest=?", (MODEL_VERSION, key)
    ).fetchone()
    is None
  ]
  vectors = []
  if missing:
    batch = encoder.encode_passages([texts[key] for key in missing]).astype("<f4")
    for key, v in zip(missing, batch, strict=True):
      if v.ndim != 1 or not np.isclose(np.linalg.norm(v), 1):
        raise ValueError("invalid passage vector")
      vectors.append((MODEL_VERSION, key, texts[key], v.tobytes()))
  with db:
    db.executemany("INSERT OR IGNORE INTO rag_vectors VALUES(?,?,?,?)", vectors)
    for kind, root, refs in groups:
      prefix = f"{root} · fragmento "
      # Both lookups use the source-coordinate index, including across a change in fragment count.
      existing = db.execute(
        """SELECT origin,credit,digest FROM rag_sources WHERE kind=? AND model=? AND origin=?
           UNION ALL SELECT origin,credit,digest FROM rag_sources
            WHERE kind=? AND model=? AND origin>=? AND origin<?""",
        (kind, MODEL_VERSION, root, kind, MODEL_VERSION, prefix, prefix + "\uffff"),
      ).fetchall()
      if existing and set(map(tuple, existing)) != set(refs):
        raise ValueError(f"conflicting source revision for {root}")
      db.executemany(
        "INSERT OR IGNORE INTO rag_sources VALUES(?,?,?,?,?)",
        [(kind, ref, credit, MODEL_VERSION, digest) for ref, credit, digest in refs],
      )


@dataclass(frozen=True)
class Scope:
  """What a lookup may read: source classes, how many passages and an optional label."""

  kinds: tuple[str, ...] = PUBLIC
  limit: int = 3
  label: str | None = None


ANY_PUBLIC = Scope()


def nearest(
  db: sqlite3.Connection,
  encoder: Encoder,
  question: str,
  scope: Scope = ANY_PUBLIC,
) -> list[Passage]:
  """Rank only the scope's source classes, optionally only documents carrying its label.
  Return the original text and its credit."""
  kinds, limit, label = scope.kinds, scope.limit, scope.label
  if not question.strip() or limit < 1 or not kinds:
    return []
  if not set(kinds) <= set(KINDS):
    raise ValueError("unknown source class")
  query = encoder.encode_queries([question])[0].astype("<f4")
  slots = ",".join("?" for _ in kinds)
  labelled = """ AND EXISTS (SELECT 1 FROM rag_labels l WHERE l.kind=s.kind AND l.label=?
        AND (s.origin=l.document OR s.origin LIKE l.document || '#%'))""" * bool(label)
  rows = db.execute(
    f"""SELECT s.kind,s.origin,v.text,s.credit,v.vector FROM rag_sources s
        JOIN rag_vectors v USING(model,digest) WHERE s.model=? AND s.kind IN ({slots}){labelled}
        ORDER BY s.kind,s.origin""",
    (MODEL_VERSION, *kinds, *([label.lower()] if label else [])),
  )
  ranked = (
    (float(query @ np.frombuffer(vector, dtype="<f4")), Passage(kind, origin, text, credit))
    for kind, origin, text, credit, vector in rows
  )
  return [p for _, p in heapq.nlargest(limit, ranked, key=lambda scored: scored[0])]


@contextmanager
def writable(data: Path) -> Iterator[sqlite3.Connection]:
  """The unified store opened for writing, with the research tables in place."""
  path = (data / "store/agathe.db").resolve()
  with closing(sqlite3.connect(f"{path.as_uri()}?mode=rw", uri=True, timeout=60)) as db:
    prepare(db)
    yield db


def tag_documents(data: Path, kind: str, labels: dict[str, list[str]]) -> int:
  """Label many documents of one kind in the unified store; returns how many were labelled."""
  with writable(data) as db:
    for doc, names in labels.items():
      tag(db, kind, [doc], names)
  return len(labels)


def index_all(data: Path, items: Iterable[Passage], kind: str) -> int:
  """Embed passages into the unified store in atomic batches, reporting progress; returns the
  count. Raises when the local encoder is missing."""
  encoder = load_encoder(data)
  if encoder is None:
    raise ValueError("Local multilingual encoder unavailable")
  count = 0
  with writable(data) as db:
    for batch in batched(items, 32):
      put(db, encoder, list(batch))
      count += len(batch)
      print(f"\rindexed {count} {kind} passages", end="", flush=True)
  print(f'\nSearch: uv run python -m agavus.retrieve.research --kind {kind} "…"')
  return count


def main() -> None:
  """Search private local holdings without starting chat or loading Agathe."""
  parser = argparse.ArgumentParser(description=__doc__)
  mode = parser.add_mutually_exclusive_group(required=True)
  mode.add_argument("question", nargs="?")
  mode.add_argument("--import-jsonl", type=Path, metavar="FILE")
  parser.add_argument("--kind", action="append", choices=KINDS)
  parser.add_argument("--label", help="only documents with this label, e.g. assunto:guarda")
  args = parser.parse_args()
  data = load_settings().data_dir
  encoder = load_encoder(data)
  if encoder is None:
    parser.exit(1, "Local multilingual encoder unavailable.\n")
  path = (data / "store/agathe.db").resolve()
  access = "rw" if args.import_jsonl else "ro"
  with closing(sqlite3.connect(f"{path.as_uri()}?mode={access}", uri=True, timeout=30)) as db:
    if args.import_jsonl:
      prepare(db)
      with Path(args.import_jsonl).open(encoding="utf-8") as stream:
        for batch in batched(stream, 32):
          put(db, encoder, [Passage(**json.loads(line)) for line in batch])
      return
    kinds = tuple(args.kind or PUBLIC)
    for p in nearest(db, encoder, args.question, Scope(kinds=kinds, label=args.label)):
      print(f"[{p.kind}] {p.origin}\n{p.text}\n{p.credit}\n")


if __name__ == "__main__":
  main()
