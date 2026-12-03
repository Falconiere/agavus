"""RAFT OAB rows: training side only, the needed article shown or removed, and what is dropped."""

import json
from collections.abc import Sequence
from pathlib import Path

from agavus.model import oab_defer
from agavus.model.baseline_set import Item
from agavus.model.cache_pool import Pool
from agavus.model.law_search import Hit
from agavus.model.oab import Question
from agavus.model.oab_defer import DEFER, GROUNDED, Job

CC = "Lei nº 10.406, de 10 de janeiro de 2002"
NEEDED = Hit("cc, art. 1.659", CC, "1.659", "Art. 1.659. Excluem-se da comunhão: …")
NEAR = Hit("cc, art. 1.658", CC, "1.658", "Art. 1.658. No regime de comunhão parcial, …")
FAR = Hit("cc, art. 1.661", CC, "1.661", "Art. 1.661. São incomunicáveis os bens …")
QUESTION = "Bens recebidos por herança entram na partilha do regime de comunhão parcial?"
DOC = """ORDEM DOS ADVOGADOS DO BRASIL Exame Página 1/2
QUESTÃO 1
ENUNCIADO
{statement}
GABARITO COMENTADO
Não, nos termos do Art. 1.659, I, do CC.
DISTRIBUIÇÃO DOS PONTOS
"""
CITES: dict[str, object] = {
  "resposta": "Não entram: o art. 1.659 do Código Civil os exclui. Procure a Defensoria Pública.",
  "fontes": [f"{CC}, art. 1.659"],
}
DEFERS: dict[str, object] = {
  "resposta": "Os trechos mostrados não trazem a regra. Procure a Defensoria Pública.",
  "fontes": [],
}


def _item(area: str = "F", item_id: str = "written-1") -> Item:
  return Item(item_id, "oab-written-train", area, (("user", QUESTION),), "Art. 1.659 do CC.")


def test_only_training_side_written_questions_not_in_the_benchmark_are_used() -> None:
  def page(statement: str, held: bool, name: str) -> dict[str, object]:
    return {"file": name, "page": 1, "held_out": held, "text": DOC.format(statement=statement)}

  pages = [
    page(QUESTION, False, "OAB 30 CIVIL.pdf"),
    page("Uma questão já usada no benchmark?", False, "OAB 31 CIVIL.pdf"),
    page("Uma questão já usada no benchmark?", True, "OAB 45 CIVIL.pdf"),
  ]
  items = oab_defer.written_items(pages)
  assert [item.messages[-1][1] for item in items] == [QUESTION]
  assert items[0].id.startswith("written-") and "1.659" in items[0].reference


def test_multiple_choice_keeps_civil_and_children_training_questions_with_their_key() -> None:
  def question(qid: str, area: str, year: int) -> Question:
    return Question(qid, "e", year, area, "Assinale.", ("a", "b", "c", "d"), "C", False)

  found = oab_defer.choice_items(
    [question("1", "CIVIL", 2015), question("2", "LABOUR", 2015), question("3", "CIVIL", 2025)]
  )
  assert [(item.id, item.reference) for item in found] == [("choice-1", "Gabarito oficial: (C) c")]


def test_distractors_never_hold_the_needed_article_and_grounded_rows_place_it() -> None:
  others = oab_defer.distractors([NEEDED, NEAR, NEAR, FAR], [NEEDED])
  assert others == [NEAR, FAR]
  shown = oab_defer.mixed(others, [NEEDED], "seed")
  assert sorted(shown, key=lambda hit: hit.number) == [NEAR, NEEDED, FAR]
  assert oab_defer.mixed(others, [NEEDED], "seed") == shown  # stable per question


def test_maria_da_penha_questions_never_defer() -> None:
  ids = [f"written-{n}" for n in range(200)]
  assert any(oab_defer.defers(_item("F", i)) for i in ids)
  assert not any(oab_defer.defers(_item("M", i)) for i in ids)


def test_answers_naming_articles_from_memory_are_dropped() -> None:
  grounded = Job(_item(), (NEAR, NEEDED), (NEEDED,))
  assert oab_defer.dropped(GROUNDED, "x Defensoria", CITES, grounded) == ""
  memory = "Pelo art. 1.661 do Código Civil, não. Procure a Defensoria Pública."
  assert oab_defer.dropped(GROUNDED, memory, CITES, grounded) == "names an article not shown"
  near: dict[str, object] = {**CITES, "fontes": [f"{CC}, art. 1.658"]}
  assert oab_defer.dropped(GROUNDED, "x Defensoria", near, grounded) == "misses the needed article"
  deferral = Job(_item(), (NEAR,), (NEEDED,))
  assert oab_defer.dropped(DEFER, "Defensoria, art. 1.658", DEFERS, deferral) == ""
  named = "Os trechos não trazem a regra, que está no art. 1.659. Procure a Defensoria."
  assert oab_defer.dropped(DEFER, named, DEFERS, deferral) == "names an article not shown"
  assert oab_defer.dropped(DEFER, "Os trechos não bastam.", DEFERS, deferral) == (
    "no Defensoria or lawyer"
  )


def _call(who: str, system: str, payload: str, *_: object) -> tuple[str, str]:
  asked = json.loads(payload)
  if system == oab_defer.NEEDED:
    assert asked["gabarito"] == "Art. 1.659 do CC."
    named = [{"lei": "10.406/2002", "artigo": "1.659"}]
    return who, json.dumps({"artigos": named, "desatualizada": False})
  shown = asked["mensagem"]
  if system in (oab_defer.GROUNDED_ANSWER, oab_defer.DEFER_ANSWER):
    has_rule = f"{CC}, art. 1.659:" in shown
    assert has_rule == (system == oab_defer.GROUNDED_ANSWER)
    return who, json.dumps(CITES if has_rule else DEFERS)
  checks = oab_defer.STYLES[GROUNDED if system == oab_defer.GROUNDED_REVIEW else DEFER].checks
  return who, json.dumps(dict.fromkeys(checks, True) | {"motivo": "ok"})


def test_each_question_gets_a_cited_row_and_its_share_a_deferral(tmp_path: Path) -> None:
  items = [_item("F", f"written-{n}") for n in range(4, 8)]
  fetched: list[tuple[str, str]] = []

  def retrieve(question: str, pairs: Sequence[tuple[str, str]]) -> tuple[list[Hit], list[Hit]]:
    fetched.extend(pairs)
    return [NEEDED], [NEEDED, NEAR, FAR]

  pool = Pool(tmp_path, lambda _: None, 2)
  records = oab_defer.run(items, pool, _call, retrieve)
  counts = oab_defer.tally(records)
  deferring = sum(oab_defer.defers(item) for item in items)
  assert fetched[0] == ("Lei 10.406/2002", "1.659")
  assert counts == {f"{GROUNDED}: kept": 4, f"{DEFER}: kept": deferring, "needed: retrieved": 4}
  assert len(oab_defer.dialogues(records)) == 4 + deferring
  assert 0 < deferring < len(items)

  def offline(*_: object) -> tuple[str, str]:
    raise ValueError("no calls once cached")

  again = oab_defer.run(items, pool, offline, retrieve)
  assert oab_defer.tally(again) == counts  # everything comes from the cache
