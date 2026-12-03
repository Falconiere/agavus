"""The panel's named articles: normalized, deduplicated per model, agreed ones first."""

from agavus.model.named_search import asked, law, number, ranked

CC, LMP = "Lei 10.406/2002", "Lei 11.340/2006"


def test_written_laws_and_numbers_are_normalized() -> None:
  assert law("Lei nº 11.340/2006") == LMP and law("Lei  10.406/2002") == CC
  assert number("art. 22, III, b") == "22" and number("1.659º") == "1.659"
  assert number("12-C") == "12-C" and number("caput") == ""


def test_articles_more_models_agree_on_come_first() -> None:
  flash = [(LMP, "art. 22, III"), (CC, "1.659"), (LMP, "art. 22, § 1º")]  # 22 twice: one vote
  gemma = [(CC, "1.659"), ("Lei nº 11.340/2006", "22")]
  qwen = [(CC, "1.661"), (LMP, "sem número")]  # a pair without a number is dropped
  assert ranked([flash, gemma, qwen]) == [
    ((LMP, "22"), 2),  # ties go to the best position, then the first model's order
    ((CC, "1.659"), 2),
    ((CC, "1.661"), 1),
  ]
  assert ranked([[], []]) == []


def test_a_follow_up_is_asked_with_the_last_turns() -> None:
  assert asked("O que é medida protetiva?", ()) == "O que é medida protetiva?"
  earlier = [("user", "Fui afastado de casa."), ("assistant", "Pela Lei 11.340/2006...")]
  text = asked("E se eu descumprir?", earlier)
  assert text.startswith("Conversa até aqui:\nPessoa: Fui afastado de casa.\nAgathe: Pela")
  assert text.endswith("Pergunta atual: E se eu descumprir?")
