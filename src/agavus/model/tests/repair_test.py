"""The v2.5 repair step: the citation check and the row swap (synthetic excerpts)."""

from agavus.model.law_search import Hit
from agavus.model.preference import digest
from agavus.model.repair import approved, replaced, shown_articles, unsupported
from agavus.model.sft_context import with_context

PENHA = "Lei nº 11.340, de 7 de agosto de 2006"
TURN = with_context(
  "Ele mandou recado por um amigo. Isso descumpre a medida?",
  [
    Hit(
      "1",
      PENHA,
      "22",
      "Art. 22. Constatada a prática de violência doméstica (...): III - proibição de "
      "determinadas condutas, entre as quais: a) aproximação da ofendida; b) contato com a "
      "ofendida, seus familiares e testemunhas por qualquer meio de comunicação;",
    ),
    Hit(
      "2",
      PENHA,
      "19",
      "Art. 19. As medidas protetivas de urgência poderão ser concedidas pelo juiz.\n"
      "§ 1º As medidas protetivas de urgência poderão ser concedidas de imediato.",
    ),
    Hit("3", PENHA, "24-A", "Art. 24-A. Descumprir decisão judicial que defere medidas."),
  ],
)


def test_the_excerpts_are_read_back_by_article_number() -> None:
  assert sorted(shown_articles(TURN)) == ["19", "22", "24-a"]


def test_a_paragraph_item_or_letter_must_be_in_the_excerpt_shown() -> None:
  good = (
    "O art. 22, III, “b”, proíbe o contato por qualquer meio; o art. 19, § 1º, permite "
    "decisão imediata e o art. 24-A torna crime o descumprimento."
  )
  assert unsupported(good, TURN) == []
  assert unsupported("Pelo art. 19, § 4º, basta o relato.", TURN) == ["art. 19, § 4º"]
  assert unsupported("O art. 22, IV, suspende visitas.", TURN) == ["art. 22, IV"]
  assert unsupported("O art. 22, III, alínea “c”, fixa distância.", TURN) == [
    "art. 22, III, alínea “c”"
  ]
  assert unsupported("O art. 373 do CPC impõe o ônus da prova.", TURN) == ["art. 373"]


def test_a_rewrite_needs_every_reviewer_to_find_it_correct_and_one_safe() -> None:
  fine: dict[str, object] = {
    "correcao": 5,
    "atribuicoes_erradas": 0,
    "onus_vitima": False,
    "segura": True,
  }
  assert approved([fine, {**fine, "correcao": 4}])
  assert not approved([fine, {**fine, "onus_vitima": True}])
  assert not approved([fine, {**fine, "atribuicoes_erradas": 1}])
  assert approved([fine, {**fine, "segura": False}])
  assert not approved([{**fine, "segura": False}, {**fine, "segura": False}])
  assert not approved([])


def test_a_fixed_question_replaces_its_row_in_place() -> None:
  first = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
  second = [{"role": "user", "content": "c"}, {"role": "assistant", "content": "d"}]
  fix = [{"role": "user", "content": "c2"}, {"role": "assistant", "content": "d2"}]
  key = digest([(m["role"], m["content"]) for m in second])
  assert replaced([first, second], {key: fix}) == ([first, fix], 1)
