"""Regression tests for distilled dialogue examples and review acceptance."""

import json

import pytest

from agavus.model.dialogues.distill import make_example, passed
from agavus.model.dialogues.evidence import Statutes
from agavus.model.dialogues.scenarios import Turn
from agavus.model.law_search import Hit

REF = "Lei 11.340/2006, art. 22"
TEXT = "Art. 22. O juiz poderá aplicar medidas protetivas. § 1º A medida protege a ofendida."


@pytest.fixture
def laws() -> Statutes:
  """One minimal official article with a citable source key."""
  hit = Hit(
    "https://www.planalto.gov.br/ccivil_03/_ato2004-2006/2006/lei/l11340.htm, art. 22",
    "Lei Maria da Penha",
    "22",
    TEXT,
  )
  return Statutes({REF: hit}, {"Lei Maria da Penha, art. 22.": REF})


def test_legal_example_uses_verified_excerpt_and_official_provenance(laws: Statutes) -> None:
  turn = Turn("Quais medidas o juiz pode aplicar?", "citar", REF, "medidas protetivas")
  teacher_answer = "O juiz certamente vai conceder tudo no seu caso."

  example = make_example(turn, laws, turn.user, teacher_answer, "teacher:untrusted")

  excerpt = laws.exemplar(turn)
  assert [role for role, _ in example.turns] == ["user", "assistant"]
  assert example.turns[0][0] == "user"
  assert excerpt in example.turns[0][1] and turn.user in example.turns[0][1]
  assert example.turns[1] == ("assistant", excerpt)
  assert example.origin_ref == laws.articles[REF].origin_ref
  assert teacher_answer not in " ".join(text for _, text in example.turns)


def test_everyday_example_preserves_teacher_text(laws: Statutes) -> None:
  turn = Turn("Como foi sua manhã?", example="Não usado para esta resposta.")

  example = make_example(turn, laws, turn.user, "Foi tranquila, obrigada.", "daily:synthetic/7")

  assert example.turns == (("user", turn.user), ("assistant", "Foi tranquila, obrigada."))
  assert example.origin_ref == "daily:synthetic/7"


@pytest.mark.parametrize(
  ("review", "expected"),
  [
    (
      json.dumps({"fluency": 4, "adequacy": 4, "supported": True, "reason": "Cita o trecho."}),
      True,
    ),
    (
      json.dumps({"fluency": 3, "adequacy": 5, "supported": True, "reason": "Pouca fluência."}),
      False,
    ),
    (
      json.dumps({"fluency": 5, "adequacy": 5, "supported": False, "reason": "Sem apoio textual."}),
      False,
    ),
  ],
)
def test_passed_requires_supported_scores_at_least_four(review: str, expected: bool) -> None:
  assert passed(review) is expected


@pytest.mark.parametrize(
  "review",
  [
    "not json",
    json.dumps([]),
    json.dumps({"fluency": 4, "adequacy": 4, "supported": True}),
    json.dumps({"fluency": 6, "adequacy": 4, "supported": True, "reason": "Fora da escala."}),
    json.dumps({"fluency": True, "adequacy": 4, "supported": True, "reason": "Tipo inválido."}),
    json.dumps({"fluency": 4, "adequacy": 4, "supported": "true", "reason": "Tipo inválido."}),
    json.dumps({"fluency": 4, "adequacy": 4, "supported": True, "reason": "   "}),
    json.dumps({"fluency": 4, "adequacy": 4, "supported": True, "reason": "Válido.", "extra": 1}),
  ],
)
def test_passed_rejects_invalid_review_schema(review: str) -> None:
  with pytest.raises(ValueError):
    passed(review)
