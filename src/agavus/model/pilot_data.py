"""Fixed, privacy-screened inputs for the 1,024-token depth pilot."""

import hashlib
import json
import re
import sqlite3
import sys
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch import Tensor

from agavus.config.settings import load_settings
from agavus.corpus.anonymize import contains_personal_data
from agavus.corpus.records import TextSource
from agavus.corpus.statutes import LAW_ALIASES, LAW_POPULAR_NAMES, STATUTES
from agavus.evals.retrievalset import HIDDEN, RetrievalItem
from agavus.model.agathe import END_ID, framed
from agavus.model.chat_search import load_extractor
from agavus.model.federal import FEDERAL_DIR
from agavus.model.passages import Extractor
from agavus.model.planalto import PLANALTO_DIR
from agavus.model.sft import prompt
from agavus.model.sft_context import NOT_FOUND, cited, with_context
from agavus.model.tokenizer import TOKENIZER_FILE, decode, encode, load_tokenizer

CONTEXT = 1024
STEPS = 25
OUTPUT = Path("lab") / "depth-inputs"
BATCHES = "batches.pt"
COUNTS = "counts.json"
CONTEXT_FIT = "context-fit.json"
RESERVE_DIVISOR = 5


@dataclass(frozen=True)
class CorpusText:
  """One safe training document with its source and grouping reference."""

  source: str
  reference: str
  text: str
  case_id: str | None = None


@dataclass(frozen=True)
class FixedBatches:
  """The fixed inputs consumed by the two architecture pilots."""

  train: Tensor
  validation: Tensor


@dataclass(frozen=True)
class ContextFit:
  """Whether a held-out extractive answer still fits in a pilot prompt."""

  id: str
  actual_outcome: str
  outcome: str
  returned_ref: str | None
  gold_missing: bool
  gold_retrieved: bool
  prompt_tokens: int
  truncated: bool
  gold_support_removed: bool
  quoted_support_removed: bool
  defer_required: bool


def _clean(text: str) -> str:
  """Whitespace-stable text used for exact duplicate detection."""
  return " ".join(text.split())


def eligible(rows: Sequence[CorpusText]) -> tuple[CorpusText, ...]:
  """Drop residual personal data and text duplicates, preserving stable corpus order."""
  result: list[CorpusText] = []
  seen: set[str] = set()
  for row in rows:
    text = _clean(row.text)
    if not text or contains_personal_data(text) or contains_personal_data(row.reference):
      continue
    digest = hashlib.sha256(text.encode()).hexdigest()
    if digest not in seen:
      seen.add(digest)
      result.append(CorpusText(row.source, row.reference, text, row.case_id))
  return tuple(result)


def _group(row: CorpusText) -> str:
  """Keep a DJEN case and all articles of a statute family on one split."""
  return row.case_id or row.reference.partition(", art.")[0]


_PROCESS = re.compile(r"\bprocesso\s+([0-9.-]+)", re.IGNORECASE)


def _djen_case_id(reference: str) -> str | None:
  """The canonical process number emitted in DJEN's citable origin reference."""
  found = _PROCESS.search(reference)
  return None if found is None or found.group(1) == "s/n" else found.group(1)


def _protected_family(row: CorpusText) -> bool:
  """Whether a public row belongs to an existing frozen exam statute family."""
  family = _group(row).casefold()
  known = (statute.name.casefold() for statute in STATUTES)
  urls = (statute.url.casefold() for statute in STATUTES)
  if any(family.startswith(name) for name in known) or any(url in family for url in urls):
    return True
  aliases = (*LAW_ALIASES, *LAW_POPULAR_NAMES.values())
  if any(alias in family for alias in aliases):
    return True
  number = re.search(r"(?:lei|/l)(\d{4,5})(?:\D|$)", family.replace(".", ""))
  protected = {
    match.group(1)
    for statute in STATUTES
    if (match := re.search(r"(\d{4,5})", statute.name.replace(".", ""))) is not None
  }
  return number is not None and number.group(1) in protected


def _reserved(row: CorpusText) -> bool:
  """Whether this case or statute family belongs to validation."""
  digest = hashlib.sha256(_group(row).encode()).digest()
  return int.from_bytes(digest[:8], "big") % RESERVE_DIVISOR == 0


def reserve(rows: Sequence[CorpusText]) -> tuple[tuple[CorpusText, ...], tuple[CorpusText, ...]]:
  """Reserve deterministic case and statute-family groups before examples are tokenized."""
  train: list[CorpusText] = []
  validation: list[CorpusText] = []
  for row in rows:
    (validation if _reserved(row) else train).append(row)
  return tuple(train), tuple(validation)


def split_counts(rows: Iterable[CorpusText], tokenizer: Tokenizer) -> dict[str, dict[str, int]]:
  """Eligible counts by source and reservation; case-derived text is training-only and excluded."""
  counts: dict[str, Counter[str]] = {}
  seen: set[str] = set()
  for original in rows:
    text = _clean(original.text)
    digest = hashlib.sha256(text.encode()).hexdigest()
    if not text or contains_personal_data(text) or contains_personal_data(original.reference):
      continue
    if digest in seen:
      continue
    seen.add(digest)
    tokens = len(encode(tokenizer, text)) + 1
    source = counts.setdefault(original.source, Counter())
    source["eligible_documents"] += 1
    source["eligible_tokens"] += tokens
    if original.source == TextSource.DJEN.value and original.case_id is None:
      source["excluded_no_case_documents"] += 1
      source["excluded_no_case_tokens"] += tokens
    elif original.source == TextSource.DJEN.value and _reserved(original):
      source["reserved_case_documents"] += 1
      source["reserved_case_tokens"] += tokens
    elif _protected_family(original):
      source["excluded_protected_documents"] += 1
      source["excluded_protected_tokens"] += tokens
    elif _reserved(original):
      source["reserved_family_documents"] += 1
      source["reserved_family_tokens"] += tokens
    else:
      source["train_documents"] += 1
      source["train_tokens"] += tokens
  return {source: dict(count) for source, count in sorted(counts.items())}


def _json_rows(path: Path, source: str) -> Iterator[CorpusText]:
  """Public JSONL rows from the saved official or attributed text collections."""
  for line in path.read_text(encoding="utf-8").splitlines():
    row = json.loads(line)
    yield CorpusText(source, str(row.get("origin_ref", row.get("url", path))), str(row["text"]))


def public_rows(data_dir: Path) -> Iterator[CorpusText]:
  """Only public statutes, federal law, and Planalto articles feed transferable pilot inputs."""
  for path in sorted((data_dir / FEDERAL_DIR).glob("*.jsonl")):
    yield from (row for row in _json_rows(path, "federal") if not _protected_family(row))
  for path in sorted((data_dir / PLANALTO_DIR / "articles").rglob("*.jsonl")):
    yield from (row for row in _json_rows(path, "planalto") if not _protected_family(row))


def all_rows(data_dir: Path) -> Iterator[CorpusText]:
  """Every locally admitted source, streamed so counts do not retain corpus text in memory."""
  store_uri = (data_dir / "store/agathe.db").resolve().as_uri() + "?mode=ro"
  with closing(sqlite3.connect(store_uri, uri=True)) as connection:
    rows = connection.execute(
      "SELECT source, origin_ref, text FROM texts WHERE source IN (?, ?) ORDER BY id",
      (TextSource.STATUTE.value, TextSource.DJEN.value),
    )
    for source, reference, text in rows:
      canonical = _djen_case_id(str(reference)) if source == TextSource.DJEN.value else None
      yield CorpusText(str(source), str(reference), str(text), canonical)
  for source, folder in (("federal", FEDERAL_DIR), ("planalto", PLANALTO_DIR / "articles")):
    for path in sorted((data_dir / folder).rglob("*.jsonl")):
      yield from _json_rows(path, source)
  wiki = data_dir / "lab/text/wikipedia-pt.jsonl"
  if wiki.is_file():
    yield from _json_rows(wiki, "wikipedia")


def public_tokens(
  data_dir: Path, tokenizer: Tokenizer, need_train: int, *, allow_short: bool = False
) -> tuple[list[int], list[int]]:
  """Pack bounded, deduplicated training and held-out streams from distinct public families."""
  train: list[int] = []
  validation: list[int] = []
  seen: set[str] = set()
  need_validation = CONTEXT + 1
  for row in public_rows(data_dir):
    clean = _clean(row.text)
    digest = hashlib.sha256(clean.encode()).hexdigest()
    if (
      not clean
      or digest in seen
      or contains_personal_data(clean)
      or contains_personal_data(row.reference)
    ):
      continue
    seen.add(digest)
    target = validation if _reserved(row) else train
    if len(target) < (need_validation if target is validation else need_train):
      target.extend((*encode(tokenizer, clean), END_ID))
    if len(train) >= need_train and len(validation) >= need_validation:
      break
  if (
    not train or (len(train) < need_train and not allow_short) or len(validation) < need_validation
  ):
    raise ValueError("insufficient public text for the requested token budget")
  return train[:need_train], validation[:need_validation]


def public_batches(data_dir: Path, tokenizer: Tokenizer) -> FixedBatches:
  """The two depth candidates consume the same fixed next-token windows."""
  return batches(*public_tokens(data_dir, tokenizer, STEPS * (CONTEXT + 1)))


def batches(train: Sequence[int], validation: Sequence[int]) -> FixedBatches:
  """Consecutive next-token rows; fail rather than recycle any corpus text."""
  width = CONTEXT + 1
  wanted = STEPS * width
  if len(train) < wanted or len(validation) < width:
    raise ValueError("eligible reserved corpus does not fill fixed pilot batches")
  return FixedBatches(
    torch.tensor(train[:wanted], dtype=torch.long).reshape(STEPS, width),
    torch.tensor(validation[:width], dtype=torch.long).reshape(1, width),
  )


def save_batches(folder: Path, value: FixedBatches) -> Path:
  """Persist tensor-only inputs, never their source text or references."""
  folder.mkdir(parents=True, exist_ok=True)
  path = folder / BATCHES
  staged = path.with_suffix(".partial")
  torch.save({"train": value.train, "validation": value.validation}, staged)
  staged.replace(path)
  return path


def _retained(text: str, evidence: str) -> bool:
  """Exact normalized evidence retained after decoding the model's actual suffix window."""
  return _clean(evidence) in _clean(text)


def _corpus_ref(reference: str) -> str:
  """Map Planalto citations back to the retrieval set's corpus statute reference."""
  law, separator, article = reference.partition(", art. ")
  names = {statute.url: statute.name for statute in STATUTES}
  return names.get(law, law) + separator + article


def context_fit(
  tokenizer: Tokenizer, extractor: Extractor, items: Sequence[RetrievalItem] = HIDDEN
) -> tuple[ContextFit, ...]:
  """Measure 1,024-token fit using the live extract-or-defer decision path."""
  measured: list[ContextFit] = []
  for item in items:
    answer, hits, choice = extractor.answer(item.text)
    shown = with_context(item.text, hits)
    kept = framed(tokenizer, prompt(shown))[:-1][-CONTEXT:]
    retained = decode(tokenizer, kept)
    gold = next((hit for hit in hits if _corpus_ref(hit.origin_ref) in item.relevant), None)
    gold_removed = gold is not None and not (
      _retained(retained, gold.text) and _retained(retained, cited(gold))
    )
    quoted_removed = choice is not None and not (
      _retained(retained, choice.passage.text) and _retained(retained, cited(choice.passage.hit))
    )
    actual = "deferred" if answer == NOT_FOUND else "quoted"
    defer = actual == "quoted" and quoted_removed
    measured.append(
      ContextFit(
        item.id,
        actual,
        "deferred" if defer else actual,
        None if choice is None else choice.passage.hit.origin_ref,
        gold is None,
        gold is not None,
        len(framed(tokenizer, prompt(shown))) - 1,
        len(framed(tokenizer, prompt(shown))) - 1 > CONTEXT,
        gold_removed,
        quoted_removed,
        defer,
      )
    )
  return tuple(measured)


def _write_json(path: Path, value: object) -> None:
  """Write compact metadata as one complete replacement."""
  staged = path.with_suffix(".partial")
  staged.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
  staged.replace(path)


def write_context_fit(data_dir: Path, tokenizer: Tokenizer, extractor: Extractor) -> Path:
  """Checkpoint each held-out extraction locally so retries resume without repeated retrieval."""
  folder = data_dir / OUTPUT
  folder.mkdir(parents=True, exist_ok=True)
  progress = folder / "context-fit-progress.json"
  done: dict[str, object] = {}
  if progress.is_file():
    loaded = json.loads(progress.read_text(encoding="utf-8"))
    if isinstance(loaded, dict):
      done = loaded
  for item in HIDDEN:
    if item.id not in done:
      done[item.id] = asdict(context_fit(tokenizer, extractor, (item,))[0])
      _write_json(progress, done)
  path = folder / CONTEXT_FIT
  _write_json(path, [done[item.id] for item in HIDDEN])
  return path


def _excluded_inventory(data_dir: Path) -> dict[str, str]:
  """Large snapshots omitted until their own attribution and privacy loaders exist."""
  excluded: dict[str, str] = {}
  if (data_dir / "lab/text/fineweb2-por").is_dir():
    excluded["fineweb2-por"] = "Parquet snapshot lacks the admitted residual-data scan manifest."
  if (data_dir / "lab/text/wikipedia-full").is_dir():
    excluded["wikipedia-full"] = "Parquet snapshot is not loaded with row-level attribution."
  return excluded


def write_counts(data_dir: Path, tokenizer: Tokenizer) -> Path:
  """Persist source counts separately from the small, ready-to-transfer batch artifact."""
  folder = data_dir / OUTPUT
  folder.mkdir(parents=True, exist_ok=True)
  path = folder / COUNTS
  _write_json(
    path,
    {
      "context": CONTEXT,
      "steps": STEPS,
      "sources": split_counts(all_rows(data_dir), tokenizer),
      "transfer_sources": ("federal", "planalto"),
      "inventory_excluded": _excluded_inventory(data_dir),
    },
  )
  return path


def prepare(data_dir: Path) -> tuple[Path, Path, Path]:
  """Create reproducible batches, source counts, and held-out retrieval fit evidence."""
  tokenizer = load_tokenizer(data_dir / TOKENIZER_FILE)
  folder = data_dir / OUTPUT
  inputs = save_batches(folder, public_batches(data_dir, tokenizer))
  write_counts(data_dir, tokenizer)
  extractor = load_extractor(data_dir, data_dir / "store" / "agathe.db")
  if extractor is None:
    raise ValueError("retrieval extractor is unavailable")
  write_context_fit(data_dir, tokenizer, extractor)
  return inputs, folder / COUNTS, folder / CONTEXT_FIT


def main() -> int:
  """Prepare the fixed pilot files under the configured ignored data directory."""
  for path in prepare(load_settings().data_dir):
    print(path)
  return 0


if __name__ == "__main__":
  sys.exit(main())
