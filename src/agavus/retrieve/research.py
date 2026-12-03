"""Local passage retrieval on LanceDB, with source-specific access, credits and labels.

One embedded LanceDB table (`<data_dir>/store/lancedb`, table `passages`) holds every passage:
its source class (`kind`), citable `origin`, `credit`, verbatim `text`, `labels` and the local
E5 vector. Lookups are hybrid: LanceDB's BM25 full-text index (Portuguese stemming, accents
folded) fused with the vector search by reciprocal rank fusion, after a SQL prefilter that
admits only the requested kinds, so private collections never leak into default lookups.
"""

import argparse
import hashlib
import json
import sqlite3
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import batched
from pathlib import Path
from typing import cast

import lancedb
import numpy as np
import pyarrow as pa
from lancedb.index import FTS
from lancedb.rerankers import RRFReranker
from lancedb.table import Table

from agavus.config.settings import load_settings
from agavus.corpus.anonymize import contains_personal_data
from agavus.retrieve.encoder import MODEL_VERSION, IndexEncoder, load_encoder

PUBLIC = ("statute", "publication")
# "case": the owner's redacted private case (agavus.model.case); "oab": bar-exam questions and
# official answers (agavus.model.oab); "court": anonymized DJEN decisions; "precedent": STF and
# STJ súmulas, theses and themes (agavus.model.precedents). All four are only read when asked.
KINDS = (
  *PUBLIC,
  "reference",
  "validation",
  "example",
  "asr-review",
  "case",
  "oab",
  "court",
  "precedent",
)
FOLDER = Path("store/lancedb")
TABLE = "passages"  # e5 (the original table); other encoders get their own, see table_name
DIMENSION = 384  # multilingual-e5-small
FRAGMENT = " · fragmento "
PLANALTO = "array_has(labels, 'fonte:planalto')"  # the full federal store; curated rows lack it
# Above every correct first hit on retrieval dev (Qwen3, max 0.789); only the Qwen3 table holds
# Planalto rows, so the value is never applied to another encoder's distances.
FALLBACK_DISTANCE = 0.8


@dataclass(frozen=True)
class Passage:
  """One citable occurrence of a passage, including its source class and optional labels."""

  kind: str
  origin: str
  text: str
  credit: str
  labels: tuple[str, ...] = field(default=(), compare=False)


@dataclass(frozen=True)
class Scope:
  """What a lookup may read: source classes, how many passages and an optional label."""

  kinds: tuple[str, ...] = PUBLIC
  limit: int = 3
  label: str | None = None


ANY_PUBLIC = Scope()


def schema(dimension: int) -> pa.Schema:
  """Columns of a passages table for vectors of `dimension`."""
  return pa.schema(
    [
      ("kind", pa.string()),
      ("root", pa.string()),
      ("origin", pa.string()),
      ("document", pa.string()),
      ("credit", pa.string()),
      ("text", pa.string()),
      ("digest", pa.string()),
      ("model", pa.string()),
      ("labels", pa.list_(pa.string())),
      ("vector", pa.list_(pa.float32(), dimension)),
    ]
  )


def table_name(version: str) -> str:
  """One table per encoder, so switching models never mixes vectors."""
  if version == MODEL_VERSION:
    return TABLE
  return f"{TABLE}-" + "".join(
    char if char.isalnum() else "-" for char in version.split("@", maxsplit=1)[0]
  )


def document(origin: str) -> str:
  """The document a passage belongs to: its origin without '#page' or fragment suffixes."""
  return origin.split("#", 1)[0].split(FRAGMENT, 1)[0]


def quoted(value: str) -> str:
  """A SQL string literal."""
  return "'" + value.replace("'", "''") + "'"


def open_table(folder: Path, version: str = MODEL_VERSION, dimension: int = DIMENSION) -> Table:
  """The passages table of one encoder, created empty on first use."""
  db = lancedb.connect(str(folder))
  name = table_name(version)
  if db.table_exists([name]):
    return db.open_table(name)
  return db.create_table(name, schema=schema(dimension))


def fragment_rows(p: Passage, encoder: IndexEncoder) -> list[dict[str, object]]:
  """One row per fragment, without vectors yet."""
  if p.kind not in KINDS or not all(x.strip() for x in (p.origin, p.credit, p.text)):
    raise ValueError("invalid passage or missing source attribution")
  if contains_personal_data(p.text):
    raise ValueError("passage failed the residual privacy scan")
  pieces = encoder.passage_parts(p.text)
  labels = sorted({label.strip().lower() for label in p.labels if label.strip()})
  return [
    {
      "kind": p.kind,
      "root": p.origin,
      "origin": p.origin if len(pieces) == 1 else f"{p.origin}{FRAGMENT}{i}/{len(pieces)}",
      "document": document(p.origin),
      "credit": p.credit,
      "text": text,
      "digest": hashlib.sha256(text.encode()).hexdigest(),
      "model": encoder.version,
      "labels": labels,
    }
    for i, text in enumerate(pieces, 1)
  ]


def _existing(
  table: Table, kind: str, roots: Sequence[str]
) -> dict[str, set[tuple[str, str, str]]]:
  """Stored (origin, credit, digest) per root for these roots of one kind."""
  found: dict[str, set[tuple[str, str, str]]] = {}
  if not roots or table.count_rows() == 0:
    return found
  where = f"kind = {quoted(kind)} AND root IN ({', '.join(quoted(r) for r in roots)})"
  for row in table.search().where(where).select(["root", "origin", "credit", "digest"]).to_list():
    found.setdefault(str(row["root"]), set()).add(
      (str(row["origin"]), str(row["credit"]), str(row["digest"]))
    )
  return found


def put(
  table: Table, encoder: IndexEncoder, passages: Sequence[Passage], *, check: bool = True
) -> int:
  """Index a batch; reruns add nothing and a changed source text raises. Returns rows added.
  `check=False` skips the stored-row lookup, for a fresh table whose caller tracks progress."""
  rows = [row for p in passages for row in fragment_rows(p, encoder)]
  fresh: list[dict[str, object]] = [] if check else rows
  for kind in {str(row["kind"]) for row in rows} if check else ():
    mine = [row for row in rows if row["kind"] == kind]
    stored = _existing(table, kind, sorted({str(row["root"]) for row in mine}))
    for root in {str(row["root"]) for row in mine}:
      wanted = {
        (str(r["origin"]), str(r["credit"]), str(r["digest"])) for r in mine if r["root"] == root
      }
      if root in stored and stored[root] != wanted:
        raise ValueError(f"conflicting source revision for {root}")
      if root not in stored:
        fresh += [row for row in mine if row["root"] == root]
  if not fresh:
    return 0
  vectors = encoder.encode_passages([str(row["text"]) for row in fresh]).astype("<f4")
  for row, vector in zip(fresh, vectors, strict=True):
    if vector.ndim != 1 or not np.isclose(np.linalg.norm(vector), 1):
      raise ValueError("invalid passage vector")
    row["vector"] = vector.tolist()
  table.add(fresh)
  return len(fresh)


def build_text_index(table: Table) -> None:
  """(Re)build the BM25 full-text index: Portuguese stemming, accents and case folded."""
  if table.count_rows():
    config = FTS(language="Portuguese", stem=True, remove_stop_words=True, ascii_folding=True)
    table.create_index("text", config=config, replace=True)


def _where(scope: Scope) -> str:
  if not set(scope.kinds) <= set(KINDS):
    raise ValueError("unknown source class")
  clause = f"kind IN ({', '.join(quoted(kind) for kind in scope.kinds)})"
  if scope.label:
    clause += f" AND array_has(labels, {quoted(scope.label.lower())})"
  return clause


def _closest(table: Table, vector: list[float], where: str, limit: int) -> list[dict[str, object]]:
  return table.search(vector).where(where, prefilter=True).limit(limit).to_list()


def nearest(
  table: Table, encoder: IndexEncoder, question: str, scope: Scope = ANY_PUBLIC
) -> list[Passage]:
  """Lookup inside the scope's kinds and label; original texts and credits come back.

  With statutes in scope the search is by meaning only over the curated statutes, and the full
  Planalto store joins only when the best curated match is farther than FALLBACK_DISTANCE
  (docs/evals.md, 2026-12-02: BM25 fusion and the full store both cost first hits). Other
  scopes are hybrid (BM25 + vector, RRF), or vector-only before the text index exists.
  Vectors are normalized, so the default L2 distance ranks exactly like cosine."""
  if not question.strip() or scope.limit < 1 or not scope.kinds or table.count_rows() == 0:
    return []
  vector = encoder.encode_queries([question])[0].astype("<f4").tolist()
  where = _where(scope)
  if "statute" in scope.kinds:
    rows = _closest(table, vector, f"{where} AND NOT {PLANALTO}", scope.limit)
    if not rows or float(cast(float, rows[0]["_distance"])) > FALLBACK_DISTANCE:
      rows += _closest(table, vector, f"{where} AND {PLANALTO}", scope.limit)
      rows = sorted(rows, key=lambda row: float(cast(float, row["_distance"])))[: scope.limit]
  elif table.list_indices():
    rows = (
      table.search(query_type="hybrid", vector_column_name="vector", fts_columns="text")
      .vector(vector)
      .text(question)
      .where(where, prefilter=True)
      .rerank(RRFReranker())
      .limit(scope.limit)
      .to_list()
    )
  else:
    rows = _closest(table, vector, where, scope.limit)
  return [
    Passage(str(row["kind"]), str(row["origin"]), str(row["text"]), str(row["credit"]))
    for row in rows
  ]


def tag(table: Table, kind: str, documents: Iterable[str], labels: Iterable[str]) -> int:
  """Add labels to whole documents (e.g. 'assunto:guarda'); returns how many rows changed."""
  names = sorted({label.strip().lower() for label in labels if label.strip()})
  changed = 0
  for doc in documents:
    where = f"kind = {quoted(kind)} AND document = {quoted(doc)}"
    for row in table.search().where(where).select(["origin", "labels"]).to_list():
      merged = sorted(set(row["labels"] or []) | set(names))
      if merged != sorted(row["labels"] or []):
        table.update(
          where=f"{where} AND origin = {quoted(str(row['origin']))}", values={"labels": merged}
        )
        changed += 1
  return changed


def index_encoder(data: Path, name: str | None = None) -> IndexEncoder | None:
  """The configured research encoder (`AGAVUS_RESEARCH_ENCODER`); None if e5 is not installed."""
  if (name or load_settings().research_encoder) == "qwen3":
    from agavus.retrieve.qwen3 import Qwen3Encoder  # noqa: PLC0415 - torch only when chosen

    return Qwen3Encoder(data / "models" / "qwen3")
  return load_encoder(data)


def read_store(data: Path) -> sqlite3.Connection:
  """The unified store (`<data_dir>/store/agathe.db`) opened read-only; close it after use."""
  path = (data / "store/agathe.db").resolve()
  return sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)


def encoder_table(data: Path, encoder: IndexEncoder) -> Table:
  """The passages table that belongs to this encoder."""
  return open_table(data / FOLDER, encoder.version, encoder.dimension)


@contextmanager
def writable(data: Path, encoder: IndexEncoder) -> Iterator[Table]:
  """The encoder's passages table for writing; the text index is rebuilt when the caller is done."""
  table = encoder_table(data, encoder)
  yield table
  build_text_index(table)


def tag_documents(data: Path, kind: str, labels: dict[str, list[str]]) -> int:
  """Label many documents of one kind in every encoder's table; returns how many."""
  tables = [
    lancedb.connect(str(data / FOLDER)).open_table(name)
    for name in lancedb.connect(str(data / FOLDER)).list_tables().tables
  ]
  for table in tables:
    _tag_all(table, kind, labels)
  return len(labels)


def _tag_all(table: Table, kind: str, labels: dict[str, list[str]]) -> None:
  for doc, names in labels.items():
    tag(table, kind, [doc], names)


def index_all(
  data: Path, items: Iterable[Passage], kind: str, report: Callable[[int], None] | None = None
) -> int:
  """Embed passages in batches with progress (`report` gets the running count); returns how
  many passages were seen. Raises when the local encoder is missing."""
  encoder = index_encoder(data)
  if encoder is None:
    raise ValueError("Local multilingual encoder unavailable")
  count = 0
  with writable(data, encoder) as table:
    for number, batch in enumerate(batched(items, 32), 1):
      put(table, encoder, list(batch))
      count += len(batch)
      print(f"\rindexed {count} {kind} passages", end="", flush=True)
      if report:
        report(count)
      if number % 200 == 0:
        table.optimize()  # merge small per-batch fragments so lookups stay fast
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
  encoder = index_encoder(data)
  if encoder is None:
    parser.exit(1, "Local multilingual encoder unavailable.\n")
  if args.import_jsonl:
    with Path(args.import_jsonl).open(encoding="utf-8") as stream:
      index_all(data, (Passage(**json.loads(line)) for line in stream), "imported")
    return
  table = encoder_table(data, encoder)
  scope = Scope(kinds=tuple(args.kind or PUBLIC), label=args.label)
  for p in nearest(table, encoder, args.question, scope):
    print(f"[{p.kind}] {p.origin}\n{p.text}\n{p.credit}\n")


if __name__ == "__main__":
  main()
