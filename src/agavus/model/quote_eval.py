"""Evaluate the local chat extractor on retrieval DEV by primary article identity."""

import argparse
import json
import sqlite3
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from agavus.config.settings import load_settings
from agavus.corpus.statutes import STATUTES
from agavus.evals.retrieval import rank_of
from agavus.evals.retrievalset import DEV, RetrievalItem
from agavus.model.chat_search import load_extractor
from agavus.model.law_search import SEARCH_FILE
from agavus.model.passages import Extractor
from agavus.model.sft_context import NOT_FOUND
from agavus.taxonomy.labeling import STATUTE_AREA

# The extractor cites domain statutes by Planalto URL; DEV cites the same laws by corpus name.
LAW_NAMES = {law.url: law.name for law in STATUTES}


def corpus_ref(origin_ref: str) -> str:
  """Use the gold law name for a known URL, preserving its exact article (including suffix)."""
  law, separator, article = origin_ref.partition(", art. ")
  return LAW_NAMES.get(law, law) + separator + article


@dataclass(frozen=True)
class QuoteCase:
  """One DEV question with its consulted references, displayed answer and article verdict."""

  id: str
  question: str
  area: str
  label_source: str
  relevant: tuple[str, ...]
  candidates: tuple[str, ...]
  relevant_rank: int
  shown: str
  cited_ref: str | None
  outcome: str


def judge_quote(item: RetrievalItem, extractor: Extractor) -> QuoteCase:
  """Use the chatbot's answer, including its deferrals and explicit article lookups."""
  areas = {STATUTE_AREA[ref.partition(", art. ")[0]] for ref in item.relevant}
  if len(areas) != 1:
    raise ValueError(f"{item.id}: expected statutes must identify one area")
  shown, hits, choice = extractor.answer(item.text)
  candidates = tuple(corpus_ref(hit.origin_ref) for hit in hits)
  ref = None
  outcome = "deferred"
  if shown != NOT_FOUND:
    if choice is None:
      raise ValueError(f"{item.id}: displayed quote has no source")
    ref = corpus_ref(choice.passage.hit.origin_ref)
    outcome = "correct" if ref in item.relevant else "wrong"
  return QuoteCase(
    item.id,
    item.text,
    areas.pop(),
    "statute_map",
    item.relevant,
    candidates,
    rank_of(candidates, item.relevant),
    shown,
    ref,
    outcome,
  )


def summary(cases: Sequence[QuoteCase]) -> list[str]:
  """Question and citation counts by expected area and over the whole DEV set."""
  lines = ["area   total  correct  wrong  deferred  relevant among candidates"]
  groups = {
    area: [case for case in cases if case.area == area]
    for area in sorted({case.area for case in cases})
  }
  for area, group in [*groups.items(), ("all", cases)]:
    counts = Counter(case.outcome for case in group)
    found = sum(case.relevant_rank > 0 for case in group)
    lines.append(
      f"{area:<6} {len(group):>5} {counts['correct']:>8} {counts['wrong']:>6}"
      f" {counts['deferred']:>9} {found:>26}"
    )
  return lines


def run_eval_quotes(arguments: Sequence[str]) -> int:
  """CLI: measure the same extractive pipeline as the server, on DEV alone."""
  data_dir = load_settings().data_dir
  parser = argparse.ArgumentParser(prog="python -m agavus.model eval-quotes")
  parser.add_argument("--search", type=Path, default=data_dir / SEARCH_FILE)
  parser.add_argument("--out", type=Path, default=data_dir / "lab/eval-quotes-dev.jsonl")
  options = parser.parse_args(arguments)
  try:
    if not options.search.is_file():
      raise ValueError(f"no search index at {options.search}")
    extractor = load_extractor(data_dir, options.search)
    if extractor is None:
      raise ValueError("missing reranker; run fetch-reranker first")
    cases = []
    for item in DEV:
      case = judge_quote(item, extractor)
      cases.append(case)
      print(f"{case.id}: {case.outcome}", flush=True)
    options.out.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.dumps(asdict(case), ensure_ascii=False) for case in cases]
    options.out.write_text("\n".join(rows) + "\n", encoding="utf-8")
  except (OSError, ValueError, sqlite3.Error) as error:
    print(f"lab: eval-quotes failed: {error}")
    return 1
  print(f"eval-quotes: retrieval DEV → {options.out}")
  print("\n".join(summary(cases)))
  return 0
