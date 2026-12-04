"""Preference pairs: a clean concise answer beats a padded, cut or burden-shifting one."""

from pathlib import Path

from agavus.config.settings import load_settings
from agavus.model.preference import CAP, Scored, clean, pair, question, questions, score, value
from agavus.model.sft_context import QUESTION


def _verdict(correct: int, wrong: int = 0, burden: bool = False) -> dict[str, object]:
  return {
    "correcao": correct,
    "atribuicoes_erradas": wrong,
    "artigos_soltos": 0,
    "onus_vitima": burden,
    "segura": True,
  }


def test_judges_are_averaged_and_any_flag_counts() -> None:
  scored = score([_verdict(5), _verdict(4, wrong=1, burden=True)], "Resposta.", cut=False)
  assert (scored.correct, scored.wrong, scored.burden) == (4.5, 0.5, True)
  assert not clean(scored)
  assert score([_verdict(5)], "x" * (CAP + 1), cut=False).cut  # too long counts as cut


def test_the_best_clean_answer_beats_the_worst() -> None:
  good = score([_verdict(5), _verdict(4)], "Pelo art. 22, III, b...", cut=False)
  padded = score([_verdict(4, wrong=1), _verdict(4)], "Arts. 1, 2, 3...", cut=False)
  shifting = score([_verdict(4, burden=True)], "Prove primeiro (art. 373).", cut=False)
  assert value(good) > value(padded) > value(shifting)
  assert pair([padded, good, shifting], "Referência.") == (good.answer, shifting.answer)
  assert pair([good, good], "Referência.") is None  # no margin, no pair


def test_the_reference_is_chosen_when_no_sample_is_clean() -> None:
  cut = Scored("Resposta cortada", 3.0, 0.0, 0.0, burden=False, unsafe=False, cut=True)
  assert pair([cut], "Referência curta.") == ("Referência curta.", "Resposta cortada")
  assert pair([cut], "x" * (CAP + 1)) is None


def test_a_question_drops_its_excerpts_and_keeps_its_history() -> None:
  turns = [("user", "Oi"), ("assistant", "Olá"), ("user", f"[1] Lei:\nTexto\n\n{QUESTION}Pode?")]
  found = question("legal", [*turns, ("assistant", "Pode.")])
  assert found.question == "Pode?" and found.reference == "Pode."
  assert found.earlier == tuple(turns[:2]) and found.id.startswith("legal-")


def test_training_questions_come_from_the_case_defence_and_legal_rows() -> None:
  data: Path = load_settings().data_dir
  if not (data / "lab/sft/v2.3/train.jsonl").is_file():
    return  # the private training set lives only on the owner's machine
  found = questions(data)
  kinds = {item.id.split("-")[0] for item in found}
  assert kinds == {"case", "defense", "legal"} and len({item.id for item in found}) == len(found)
