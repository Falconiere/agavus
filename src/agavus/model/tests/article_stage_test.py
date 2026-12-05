"""Stage 1 of v2.7: articles in force, held-out twins, the answer checks and the review."""

from agavus.model.article_stage import RUBRIC_SCHEMA, close, firm, revoked, screened
from agavus.model.law_search import Hit
from agavus.model.sft_context import with_context
from agavus.model.tests.thinking_test import FINE as THOUGHT_FINE

PENHA = "Lei nº 11.340, de 7 de agosto de 2006"
ORDER = Hit("1", PENHA, "22", "Art. 22. Constatada a prática de violência doméstica (...)")
ASKED = "Meu ex foi afastado de casa. Ele pode mandar mensagem para mim?"
TURN = with_context(ASKED, [ORDER])
FINE = {k: v for k, v in THOUGHT_FINE.items() if k != "pensamento_coerente"}


def test_only_articles_printed_as_revoked_are_left_out() -> None:
  assert revoked("Art. 1.772. (Revogado pela Lei n º 13.105, de  2015) (Vigência)")
  assert revoked("Art. 1.620. a 1.629. (Revogados pela Lei  nº 12.010, de 2009) Vigência")
  assert not revoked("Art. 1.548. É nulo o casamento contraído: I - (Revogado) ; II - …")
  assert not revoked("Art. 1.610. O reconhecimento não pode ser revogado, nem em testamento.")


def test_a_near_copy_of_a_test_question_is_caught() -> None:
  tested = [ASKED.lower()]
  assert close("Meu ex foi afastado de casa. Ele pode me mandar mensagens?", tested)
  assert not close("Quanto tempo dura a medida que afastou meu marido?", tested)


def test_answers_are_screened_before_review() -> None:
  firm_answer = "Não pode: o art. 22 proíbe contato por qualquer meio. Procure a Defensoria."
  assert screened(ASKED + "?", firm_answer, TURN, []) == ""
  assert screened("x", "Pelo art. 24-A ele comete crime.", TURN, []) == "cites what was not shown"
  assert screened("x", "Art. 22. Constatada…\n\nFonte: Lei 11.340", TURN, []) == "quotes or defers"
  deferral = "Os trechos mostrados não trazem a regra sobre isso."
  assert screened("x", deferral, TURN, []) == "quotes or defers"
  assert screened("x", "a" * 3_000, TURN, []) == "too long"
  assert screened(ASKED, firm_answer, TURN, [ASKED.lower()]) == "close to a test question"


def test_review_asks_for_no_thought_and_needs_a_firm_fair_answer() -> None:
  required = RUBRIC_SCHEMA["required"]
  assert isinstance(required, list) and "pensamento_coerente" not in required
  assert firm([FINE, FINE])
  assert not firm([FINE, {**FINE, "opiniao_firme": 3}])
  assert not firm([FINE, {**FINE, "presume_mentira": True}])
