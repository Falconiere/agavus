"""Paired DEV ranking on one search result and the same real conversation prefix."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict
from functools import partial
from pathlib import Path

from agavus.model.dialogues import journal as records
from agavus.model.dialogues.candidate import Candidate, dialogue_query
from agavus.model.dialogues.evidence import Statutes
from agavus.model.dialogues.scenarios import Scenario
from agavus.model.dialogues.session import History
from agavus.model.sft_context import NOT_FOUND


def _metric(shown: str, laws: Statutes, ref: str, anchor: str) -> str:
  span = laws.identify(shown)
  if shown == NOT_FOUND:
    return "deferred"
  if not span or span.ref != ref:
    return "wrong_source"
  return (
    "includes_gold_phrase"
    if anchor.casefold() in laws.excerpt(span).casefold()
    else "other_passage"
  )


def compare(
  cases: Sequence[Scenario], laws: Statutes, baseline: Candidate, folder: Path
) -> dict[str, dict[str, int]]:
  """Use the current chat reply in history for both arms, including after a missed retrieval."""
  journal = records.Journal(folder)
  totals = {method: Counter[str]() for method in ("agathe", "bge")}
  for case in cases:
    if case.split != "dev" or all(not t.ref for t in case.turns):
      continue
    history: History = []
    for index, turn in enumerate(case.turns):
      hits = baseline.extractor.finder.hits(dialogue_query(history, turn.user))
      key = f"{case.id}/{index}"
      journal.freeze(f"hits/{key}", [asdict(hit) for hit in hits])
      if turn.ref:
        for method, counts in totals.items():
          arm = Candidate(baseline.model, baseline.extractor, method)

          rank = partial(arm.rank, turn.user, hits, history)
          answer = journal.cached(f"{method}/{key}", rank)
          counts[_metric(answer, laws, turn.ref, turn.anchor)] += 1
      history.append(("user", turn.user))
      identity = records.fingerprint(history)
      reply = journal.cached(f"chat/{identity}", partial(baseline.respond, case.group, history))
      history.append(("assistant", reply))
  report = {method: dict(counts) for method, counts in totals.items()}
  journal.store("summary", records.encoded(report))
  return report
