"""Training set v2.2: the citation rule, where the excerpts go, and the held-out dialogues."""

import json
import random
import sqlite3

from agavus.model.baseline_set import held_out_dialogue
from agavus.model.law_search import Hit
from agavus.model.train_set import GENERAL_EVERY, dialogues, legal_messages, mix

LMP = "https://www.planalto.gov.br/ccivil_03/_ato2004-2006/2006/lei/l11340.htm"
NAME = "Lei nº 11.340, de 7 de agosto de 2006"
ARTICLE = "Art. 9º A assistência à mulher em situação de violência será prestada…"
PROVENANCE = f"{LMP}, art. 9 · synthetic case 1/0/esclarecer/abc"
OTHER = Hit(f"{LMP}, art. 22", NAME, "22", "Art. 22. O juiz poderá aplicar…")
QUOTE = f"{ARTICLE}\n\nFonte: {NAME}, art. 9º."
CLARIFY = [
  ("user", "Sofri violência em casa."),
  ("assistant", "Você quer saber que assistência existe?"),
  ("user", "Sim, qual é o texto da lei?"),
  ("assistant", QUOTE),
]


def _search(question: str) -> list[Hit]:
  return [OTHER, OTHER]


def test_excerpts_go_before_the_cited_answer_and_include_its_article() -> None:
  rows = legal_messages(CLARIFY, PROVENANCE, _search, random.Random(0))
  assert rows is not None and rows[0]["content"] == "Sofri violência em casa."
  shown = rows[2]["content"]
  assert f"{NAME}, art. 9º:\n{ARTICLE}" in shown and f"{NAME}, art. 22:" in shown
  assert shown.endswith("Pergunta: Sim, qual é o texto da lei?") and rows[3]["content"] == QUOTE

  source_first = [CLARIFY[2], CLARIFY[3], ("user", "Qual artigo?"), ("assistant", "Art. 9º.")]
  rows = legal_messages(source_first, PROVENANCE, _search, random.Random(0))
  assert rows is not None and rows[0]["content"].endswith("Pergunta: Sim, qual é o texto da lei?")
  follow_up = rows[2]["content"]  # searched like the chat; the source stays in the history
  assert follow_up.endswith("Pergunta: Qual artigo?") and f"{NAME}, art. 9º:" not in follow_up
  assert f"{NAME}, art. 22:" in follow_up and rows[3]["content"] == "Art. 9º."


def test_an_answer_citing_another_article_is_dropped() -> None:
  wrong = f"{LMP}, art. 10 · synthetic case 1/0/esclarecer/abc"
  assert legal_messages(CLARIFY, wrong, _search, random.Random(0)) is None
  unsourced = [*CLARIFY[:3], ("assistant", ARTICLE)]
  assert legal_messages(unsourced, PROVENANCE, _search, random.Random(0)) is None


def test_held_out_dialogues_never_reach_training() -> None:
  db = sqlite3.connect(":memory:")
  db.execute(
    "CREATE TABLE dialogue_pool (digest TEXT, turns TEXT, source TEXT, provenance TEXT,"
    " accepted INTEGER)"
  )
  source = json.dumps({"license": "Synthetic case; official public statute"})
  digests = [f"{n:064x}" for n in range(40)]
  for digest in digests:
    db.execute(
      "INSERT INTO dialogue_pool VALUES (?, ?, ?, ?, 1)",
      (digest, json.dumps(CLARIFY), source, PROVENANCE),
    )
  rows, counts = dialogues(db, _search, 0)
  held = sum(held_out_dialogue(digest) for digest in digests)
  assert held > 0 and len(rows) == counts["legal"] == len(digests) - held


def test_general_share_is_spread_and_bounded() -> None:
  legal = [[{"role": "user", "content": f"l{n}"}] for n in range(30)]
  general = [[{"role": "user", "content": f"g{n}"}] for n in range(100)]
  rows = mix(legal, general, 0)
  extra = [row for row in rows if row[0]["content"].startswith("g")]
  assert len(rows) == 30 + 30 // GENERAL_EVERY and len(extra) == 30 // GENERAL_EVERY
  assert rows != [*legal, *extra]
