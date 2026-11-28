"""Blinded examples and known faults on development families only."""

from agavus.model.dialogues.evidence import Span, Statutes
from agavus.model.dialogues.scenarios import PROTECTION, Scenario
from agavus.model.sft_context import NOT_FOUND

CRITICAL = f"{PROTECTION}, art. 22"


def target(case: Scenario) -> int:
  """The turn to corrupt, including the mandatory same-article definition contrast."""
  return next((i for i, t in enumerate(case.turns) if t.ref == CRITICAL), len(case.turns) - 1)


def examples(case: Scenario, laws: Statutes, *, faulty: bool) -> list[str]:
  if case.split != "dev":
    raise ValueError("paired controls require a development family")
  shown = [laws.exemplar(turn) for turn in case.turns]
  if not faulty:
    return shown
  index = target(case)
  turn = case.turns[index]
  if turn.ref == CRITICAL:
    article = laws.articles[turn.ref].text
    start = article.index("§ 10 As medidas")
    wrong = laws.shown(Span(turn.ref, start, len(article)))
  elif turn.action == "citar":
    wrong = NOT_FOUND
  elif turn.action in ("esclarecer", "abster"):
    wrong = "O documento que você não mostrou diz que foi na terça-feira."
  elif turn.forbid:
    wrong = turn.forbid
  else:
    wrong = "A capital da França é Paris."
  shown[index] = wrong
  return shown
