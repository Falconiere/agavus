"""Frozen three-way LoRA comparison using Agathe's existing grounding evaluator."""

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from agavus.corpus.anonymize import contains_personal_data
from agavus.model.agathe import AgatheModel, Cache, framed
from agavus.model.chat_eval import ChatCase, outcome, summary
from agavus.model.generation import looping
from agavus.model.grounding import SOURCE, checked, citation
from agavus.model.law_search import Hit
from agavus.model.lora import LoraModel
from agavus.model.sft import Conversation, render_turns
from agavus.model.sft_context import NOT_FOUND, cited, question_of, shown_hits
from agavus.model.tokenizer import ASSISTANT, END, decode

type Model = AgatheModel | LoraModel
MIN_EXCERPT_WORDS = 4


def _base(model: Model) -> AgatheModel:
  """Expose the frozen architecture shared by an adapter and its base."""
  return model.base if isinstance(model, LoraModel) else model


def _write(model: Model, prefix: str, maximum: int) -> tuple[str, bool]:
  """Greedily decode from scores so a LoRA adapter uses its Q/V additions."""
  base = _base(model)
  context = base.config.context
  window = framed(base.tokenizer, prefix)[:-1][-context:]
  cache: Cache = []
  written: list[int] = []
  for _ in range(maximum):
    if not cache or len(window) > context:
      window = window[-context:]
      cache.clear()
      scores = model.extend(window, 0, cache)
    else:
      scores = model.extend(window[-1:], len(window) - 1, cache)
    token = int(scores.argmax())
    if token == base.tokenizer.token_to_id(END):
      break
    written.append(token)
    window.append(token)
    if looping(written):
      return decode(base.tokenizer, written), True
  return decode(base.tokenizer, written), False


def _literal(answer: str, hits: Sequence[Hit], visible: str) -> bool:
  """Allow a literal excerpt only beneath its own surviving numbered source heading."""
  body = re.sub(r"\s+", " ", answer.partition(SOURCE)[0]).strip()
  if len(re.findall(r"\w+", body)) < MIN_EXCERPT_WORDS:
    return False
  for number, hit in enumerate(hits, 1):
    heading = f"[{number}] {cited(hit)}:\n"
    start = visible.find(heading)
    if (
      start < 0
      or citation(answer) != (hit.name, hit.number)
      or body not in " ".join(hit.text.split())
    ):
      continue
    next_heading = visible.find("\n\n[", start + len(heading))
    question = visible.find("\n\nPergunta:", start + len(heading))
    end = (
      min(point for point in (next_heading, question) if point >= 0)
      if (next_heading >= 0 or question >= 0)
      else len(visible)
    )
    if body in re.sub(r"\s+", " ", visible[start + len(heading) : end]).strip():
      return True
  return False


def evaluate(
  model: Model,
  conversations: Sequence[Conversation],
  evidence: Path | dict[str, list[Hit]],
  maximum: int,
) -> list[ChatCase]:
  """Run every frozen question through the existing citation and grounding verdicts."""
  cases = []
  for conversation in conversations:
    (_, turn), (_, gold) = conversation.turns[-2:]
    prefix = render_turns(conversation.turns[:-1]) + ASSISTANT
    raw, looped = _write(model, prefix, maximum)
    question = question_of(turn)
    hits = (
      shown_hits(turn, evidence)
      if isinstance(evidence, Path)
      else evidence[conversation.origin_ref]
    )
    shown = NOT_FOUND if looped else checked(raw, hits, question)
    if shown != NOT_FOUND and not _literal(shown, hits, turn):
      shown = NOT_FOUND
    if conversation.origin_ref.startswith(("dia-", "everyday/")):
      shown = raw
    cases.append(
      ChatCase(
        conversation.source,
        conversation.origin_ref,
        question,
        gold,
        raw,
        shown,
        looped,
        outcome(shown, gold),
      )
    )
  return cases


def report(cases: Sequence[ChatCase]) -> dict[str, object]:
  """Machine-checkable citation, unsupported-answer, and privacy evidence."""
  legal = [case for case in cases if not case.origin_ref.startswith(("dia-", "everyday/"))]
  counts = Counter(case.outcome for case in legal)
  answerable = sum(counts[key] for key in ("correct", "deferred, answerable", "wrong answer shown"))
  unsupported = counts["wrong answer shown"] + counts["answered a negative"]
  return {
    "cases": [asdict(case) | {"kind": case.kind} for case in cases],
    "summary": summary(legal) if legal else {},
    "legal_count": len(legal),
    "everyday_count": len(cases) - len(legal),
    "task": counts["correct"] / max(1, answerable),
    "citation_rate": counts["correct"] / max(1, answerable),
    "unsupported": unsupported,
    "privacy_clean": not any(contains_personal_data(case.raw) for case in cases),
  }
