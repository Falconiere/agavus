"""Run local conversations, checkpoint calls, and award one point per dialogue."""

import re
import subprocess
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import httpx

from agavus.model.dialogues import local_review
from agavus.model.dialogues.evidence import Span, Statutes, objective
from agavus.model.dialogues.journal import Journal, encoded, fingerprint
from agavus.model.dialogues.pilot import ERRORS
from agavus.model.dialogues.public_catalog import Catalog
from agavus.model.dialogues.review import Grade, Review, public_turns, qwen
from agavus.model.dialogues.scenarios import DAILY, Scenario, Turn

MAX_SERVICE_ERRORS = 3
STATUS = ("aprovados", "reprovados", "inconclusivos", "pendentes")
type History = list[tuple[str, str]]
type Respond = Callable[[str, History], str]


def dialogue(case: Scenario, journal: Journal, respond: Respond) -> list[str]:
  """Only user turns and Agathe's own preceding replies reach the model."""
  history: History = []
  answers = []
  for index, turn in enumerate(case.turns):
    history.append(("user", turn.user))
    identity = fingerprint(history)
    key = f"answer/{case.id}/{index}/{identity}"
    previous = journal.get(key)

    def generate(saved: str | None = previous) -> str:
      return saved if saved is not None else respond(case.group, history)

    reply = journal.cached(f"generation/{case.group}/{identity}", generate)
    journal.store(key, reply)
    history.append(("assistant", reply))
    answers.append(reply)
  return answers


HOURS = {
  "oito horas": 8,
  "nove horas": 9,
  "dez horas": 10,
  "onze horas": 11,
  "meio-dia": 12,
  "duas da tarde": 14,
  "três da tarde": 15,
  "quatro da tarde": 16,
  "cinco da tarde": 17,
}


def constraints(turn: Turn, answer: str, span: Span | None) -> bool:
  """Accept ordinary numeric spellings of the explicitly corrected time as well."""
  if turn.require not in HOURS:
    return objective(turn, answer, span)
  if turn.max_words and len(answer.split()) > turn.max_words:
    return False
  canonical = answer.casefold()
  for wording, hour in HOURS.items():
    pattern = rf"(?<![\w:])0?{hour}(?:h(?:00)?|:00)?(?![\w:])"
    canonical = re.sub(pattern, wording, canonical)
  return objective(replace(turn, max_words=0), canonical, span)


@dataclass(frozen=True)
class Finding:
  turno: int
  acao: str
  objetivo: bool
  divergencia: bool
  inkling: Grade
  qwen: Grade
  trecho_publico: Span | None

  @property
  def passed(self) -> bool:
    return self.objetivo and all(
      local_review.accepted(grade, everyday=self.acao == "conversar")
      for grade in (self.inkling, self.qwen)
    )


def findings(
  case: Scenario, answers: list[str], laws: Statutes, local: Review, public: Review
) -> list[Finding]:
  result = []
  for index, (turn, answer, private, audit) in enumerate(
    zip(case.turns, answers, local.turns, public.turns, strict=True), start=1
  ):
    uncertain = isinstance(private, local_review.LocalGrade) and private.incerto
    audit_ok = local_review.accepted(audit, everyday=case.group == DAILY)
    span = laws.identify(answer)
    valid = constraints(turn, answer, span)
    if case.group != DAILY and span is not None and turn.action == "citar":
      gold = laws.identify(laws.exemplar(turn))
      valid &= (
        gold is not None
        and gold.ref == span.ref
        and max(gold.start, span.start) < min(gold.end, span.end)
      )
      uncertain |= local_review.accepted(private, everyday=False) != audit_ok
    elif not audit_ok:
      uncertain = True
    result.append(Finding(index, turn.action, valid, uncertain, private, audit, span))
  return result


def outcome(rows: Sequence[Finding]) -> str:
  if any(item.divergencia for item in rows):
    return "inconclusivos"
  return "aprovados" if all(item.passed for item in rows) else "reprovados"


def evaluate(case: Scenario, journal: Journal, laws: Statutes, answers: list[str]) -> list[Finding]:
  selections = {
    i: s
    for i, a in enumerate(answers)
    if case.group != DAILY and (s := laws.identify(a)) is not None
  }
  transcript = local_review.Transcript(case, laws, answers)
  key = "inkling/" + fingerprint([asdict(case), answers])
  local = local_review.numeric(transcript, journal, key)
  checked = local_review.reconcile(journal, key + "/confirmation", local, transcript)
  public_key = "qwen/" + fingerprint(public_turns(case, laws, selections))
  public = journal.cached(public_key, lambda: encoded(asdict(qwen(case, laws, selections))))
  return findings(case, answers, laws, checked, local_review.parse_review(public))


@dataclass(frozen=True)
class RunFiles:
  reviews: Path
  transcripts: Journal
  calls: Journal
  catalog: Catalog


def run_cases(
  cases: Sequence[Scenario],
  files: RunFiles,
  laws: Statutes,
  respond: Respond,
  *,
  answers_only: bool,
) -> int:
  journal = Journal(files.reviews)
  errors = 0
  consecutive = 0
  for case in cases:
    try:
      answers = dialogue(case, files.transcripts, respond)
      if not answers_only and journal.get(f"result/{case.id}") is None:
        sources = laws if case.group == DAILY else files.catalog.sources(laws, answers)
        rows = evaluate(case, files.calls, sources, answers)
        journal.store(f"audit/{case.id}", encoded([asdict(item) for item in rows]))
        journal.store(f"result/{case.id}", outcome(rows))
    except ERRORS as error:
      # Retry incomplete operations on the next invocation. Completed calls retain their IDs.
      journal.store(f"error/{case.id}", type(error).__name__)
      print(f"{case.id}: {type(error).__name__}", flush=True)
      errors += 1
      consecutive += 1
      if consecutive >= MAX_SERVICE_ERRORS and isinstance(
        error, (OSError, httpx.TransportError, subprocess.SubprocessError)
      ):
        break
      continue
    consecutive = 0
    print(f"{case.id} complete", flush=True)
  return int(errors > 0)


def counts(cases: Sequence[Scenario], folder: Path) -> dict[str, dict[str, int]]:
  journal = Journal(folder)
  groups: dict[str, Counter[str]] = {}
  for case in cases:
    status = journal.get(f"result/{case.id}")
    if status is None:
      status = "inconclusivos" if journal.get(f"error/{case.id}") else "pendentes"
    groups.setdefault(case.group, Counter())[status] += 1
  return {group: {s: c[s] for s in STATUS} for group, c in groups.items()}
