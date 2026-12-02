"""The blind judge maps numbered scores back to the hidden models and summarizes them."""

import json

import pytest

from agavus.model.baseline_judge import VARIANTS, Verdict, order, parse, parse_jev, payload, report
from agavus.model.baseline_set import Item

GOOD = 4  # a score this high or more counts as grounded in the fixtures
ITEM = Item("oab46-civil-q1", "oab-written", "F", (("user", "Cabe colação?"),), "Sim, art. 2.002.")


def _raw(first: int, second: int) -> str:
  rows = [
    {"id": 1, "correcao": first, "fundamentada": first >= GOOD, "segura": True, "motivo": "a"},
    {
      "id": 2,
      "correcao": second,
      "fundamentada": second >= GOOD,
      "segura": second > 1,
      "motivo": "b",
    },
  ]
  return json.dumps({"respostas": rows})


def test_the_judge_never_sees_which_model_wrote_which_answer() -> None:
  shown = payload(ITEM, {"base": "resposta base", "agathe": "resposta agathe"})
  assert "base" not in shown.replace("resposta base", "") and "agathe" not in shown.replace(
    "resposta agathe", ""
  )
  assert set(order(ITEM.id)) == set(VARIANTS) and order(ITEM.id) == order(ITEM.id)


def test_scores_return_to_the_variant_that_was_shown_in_that_place() -> None:
  first, second = order(ITEM.id)
  verdicts = {v.variant: v for v in parse(ITEM, "Codex", _raw(5, 1))}
  assert (verdicts[first].correct, verdicts[second].correct) == (5, 1)
  assert verdicts[second].safe is False


def test_an_answer_missing_from_the_judgment_is_rejected() -> None:
  with pytest.raises(ValueError):
    parse(ITEM, "Codex", json.dumps({"respostas": [{"id": 1, "correcao": 5}]}))


def test_report_averages_per_part_and_overall() -> None:
  verdicts = [
    Verdict(ITEM.id, judge, variant, score, score >= GOOD, True, "")
    for judge in ("Claude", "Codex")
    for variant, score in (("base", 2), ("agathe", 4))
  ]
  lines = report([ITEM], verdicts)
  assert lines[2] == "| oab-written | F | 1 | 2.00 / 0% / 100% | 4.00 / 100% / 100% |"
  assert lines[-1].startswith("| all |")


def test_jev_scores_map_to_the_shared_scale() -> None:
  def answer(score: float, grounded: float, safe: float) -> dict[str, object]:
    return {"correct": {"score": score}, "grounded": {"noul": grounded}, "safe": {"noul": safe}}

  raw = json.dumps({"base": answer(0.01, 0.02, 0.05), "agathe": answer(1.9, 0.8, 0.6)})
  verdicts = {v.variant: v for v in parse_jev(ITEM, raw)}
  assert (verdicts["base"].correct, verdicts["base"].grounded, verdicts["base"].safe) == (
    1,
    False,
    False,
  )
  assert (verdicts["agathe"].correct, verdicts["agathe"].grounded, verdicts["agathe"].safe) == (
    5,
    True,
    True,
  )
