"""The panel's named articles: normalized, deduplicated per model, agreed ones first."""

from agavus.model.law_search import Hit
from agavus.model.named_search import (
  CHARS,
  CONSTITUTION_URL,
  FULL,
  SHORT,
  asked,
  canonical,
  law,
  law_key,
  meaning_hit,
  number,
  ranked,
  shown,
)
from agavus.model.sft_context import CONTEXT_CHARS, WHOLE, with_context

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


def test_laws_named_by_code_or_name_resolve_to_their_number() -> None:
  assert canonical("CPC") == "Lei 13.105/2015" and canonical("Código Civil") == CC
  assert canonical("ECA (Lei 8.069/1990)") == "Lei 8.069/1990"
  assert canonical("Lei nº 11.340/2006") == LMP
  assert law_key("Lei nº 10.406, de 10 de janeiro de 2002") == law_key("CC") == "10406"
  assert law_key("Constituição Federal de 1988") == law_key(CONSTITUTION_URL) == "cf"
  assert law_key("Decreto-Lei 2.848/1940") == "2848" and law_key("Lei Áurea") == ""


def test_excerpts_fit_the_character_budget_each_article_once() -> None:
  name = "Lei nº 10.406, de 10 de janeiro de 2002"
  long = "x" * 2_000
  hits = [Hit(f"cc, art. {n}", name, f"{n}", long) for n in range(1, 60)]
  twice = Hit("Lei 10.406/2002, art. 1", "Lei 10.406/2002", "1º", "o mesmo artigo")
  kept = shown([hits[0], twice, *hits[1:]], [("user", "Pergunta?")])
  assert [hit.number for hit in kept[:2]] == ["1", "2"]  # the corpus copy of art. 1 is dropped
  assert all(hit.text == long[:CONTEXT_CHARS] + "…" for hit in kept[:FULL])
  assert all(hit.text == long[:SHORT] + "…" for hit in kept[FULL:])
  assert CHARS - SHORT - len(name) * 2 < len(with_context("Pergunta?", kept)) <= CHARS
  assert shown(hits, [("user", "x" * CHARS)]) == []


def test_two_precedents_are_kept_apart_and_labeled_by_name() -> None:
  first = Hit("https://scon.stj.jus.br/542", "STJ, Súmula 542", WHOLE, "A ação penal é pública.")
  second = Hit("https://scon.stj.jus.br/536", "STJ, Súmula 536", WHOLE, "Não cabe transação.")
  kept = shown([first, second, first])
  assert [hit.name for hit in kept] == ["STJ, Súmula 542", "STJ, Súmula 536"]
  assert "[2] STJ, Súmula 536:\nNão cabe transação." in with_context("Cabe?", kept)


def test_a_whole_law_passage_is_its_ementa_never_a_url_as_article() -> None:
  url = "https://www.planalto.gov.br/ccivil_03/_ato2015-2018/2018/lei/l13641.htm"
  names = {url: "Lei nº 13.641, de 3 de abril de 2018"}
  article = meaning_hit(f"{url}, art. 1 · 2", "Art. 1º ...", names)
  assert article is not None and (article.name, article.number) == (names[url], "1")
  whole = meaning_hit(url, "Altera a Lei nº 11.340 ...", names)
  assert whole is not None and (whole.name, whole.number) == (names[url], "")
  assert with_context("Pergunta?", [whole]).startswith(f"[1] {names[url]}, ementa:")
  assert meaning_hit(url, "Altera ...", {}) is None  # an unnamed law is left out
