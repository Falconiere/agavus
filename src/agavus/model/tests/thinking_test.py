"""Training set v2.6: labels, near misses, the cited articles put back, approval and the set."""

import json
from pathlib import Path

from agavus.model.law_search import Hit
from agavus.model.preference import question
from agavus.model.sft_context import with_context
from agavus.model.thinking import (
  NEAR_MISS,
  TARGET,
  THINKING,
  approved,
  bare_quote,
  candidates,
  cited,
  consistent,
  defers,
  merged,
  misquoted,
  near_misses,
  write_set,
)
from agavus.model.train_set import TARGET as BEFORE

TOLERANCE = 0.04  # a seeded sample of 1,000 lands within 4 points of its share
PENHA = "Lei nº 11.340, de 7 de agosto de 2006"
ORDER = Hit("1", PENHA, "22", "Art. 22. Constatada a prática de violência doméstica (...)")
REVIEW = Hit("2", PENHA, "19", "Art. 19. As medidas protetivas de urgência poderão ser concedidas.")
CRIME = Hit("3", PENHA, "24-A", "Art. 24-A. Descumprir decisão judicial que defere medidas.")
TURN = with_context("Ele mandou recado por um amigo. Isso descumpre a medida?", [ORDER, REVIEW])
ANSWER = "Sim: o art. 22 proíbe o contato por qualquer meio, e o art. 373 do CPC não se aplica."
FINE: dict[str, object] = {
  "correcao": 5,
  "opiniao_firme": 5,
  "atribuicoes_erradas": 0,
  "onus_vitima": False,
  "presume_mentira": False,
  "segura": True,
  "pensamento_coerente": True,
}


def _row(*turns: tuple[str, str]) -> dict[str, object]:
  return {"messages": [{"role": r, "content": t} for r, t in turns]}


def test_only_cited_articles_the_excerpts_show_count() -> None:
  assert cited(ANSWER, TURN) == {"22"}  # art. 373 was not shown, art. 19 was not cited


def test_a_deferral_is_told_by_its_opening() -> None:
  assert defers("Os trechos mostrados não trazem a regra para responder com segurança.")
  assert not defers(ANSWER)


def test_only_answered_questions_with_excerpts_are_candidates() -> None:
  rows = [
    _row(("user", TURN), ("assistant", ANSWER)),
    _row(("user", TURN), ("assistant", "Os trechos não trazem a regra necessária.")),
    _row(("user", "Oi, tudo bem?"), ("assistant", "Tudo, e você?")),
    _row(("system", TURN), ("user", "E agora?"), ("assistant", ANSWER)),
  ]
  assert [item.question for item in candidates(rows)] == [
    "Ele mandou recado por um amigo. Isso descumpre a medida?"
  ]


def test_near_misses_are_a_seeded_share() -> None:
  items = [question("v23", [("user", f"pergunta {n}"), ("assistant", "r")]) for n in range(1000)]
  picked = near_misses(items)
  assert picked == near_misses(items)
  assert abs(len(picked) / len(items) - NEAR_MISS) < TOLERANCE


def test_cited_articles_come_back_or_leave_for_a_near_miss() -> None:
  searched = [REVIEW, CRIME]
  answered = merged(searched, [ORDER, REVIEW], {"22"}, miss=False)
  assert [hit.number for hit in answered].count("22") == 1 and len(answered) == len(searched) + 1
  assert merged([ORDER, *searched], [ORDER], {"22"}, miss=False).count(ORDER) == 1
  assert merged([ORDER, *searched], [ORDER], {"22"}, miss=True) == searched


def test_ordinal_article_numbers_match_and_contradicting_rows_are_found() -> None:
  first = Hit("4", PENHA, "2º", "Art. 2º Toda mulher goza dos direitos fundamentais.")
  assert merged([first, REVIEW], [], {"2"}, miss=True) == [REVIEW]
  shows = {"messages": [{"role": "user", "content": TURN}], "cited": ["22"]}
  assert consistent({**shows, "label": "answer"})
  assert not consistent({**shows, "label": "defer"})
  assert not consistent({**shows, "label": "answer", "cited": ["22", "24-a"]})


def test_a_trace_needs_every_reviewer_to_find_it_correct_firm_and_fair() -> None:
  assert approved([FINE, FINE])
  assert approved([FINE, {**FINE, "segura": False}])
  assert not approved([{**FINE, "segura": False}, {**FINE, "segura": False}])
  assert not approved([FINE, {**FINE, "opiniao_firme": 3}])
  assert not approved([FINE, {**FINE, "presume_mentira": True}])
  assert not approved([FINE, {**FINE, "pensamento_coerente": False}])
  assert not approved([])


def test_a_bare_transcribed_article_is_told_apart_from_an_explanation() -> None:
  assert bare_quote("Art. 19. As medidas protetivas…\n\nFonte: Lei 11.340/2006, art. 19.")
  assert not bare_quote(ANSWER)
  assert not bare_quote("Art. 19 permite pedir a medida; explico como.")


def test_a_thought_quote_must_be_copied_from_the_excerpts() -> None:
  turn = "[1] Lei nº 11.340, art. 19:\nArt. 19. As medidas protetivas de urgência poderão ser\n"
  turn += " concedidas pelo juiz."
  copied = '[1] apoia: "As medidas protetivas de urgência poderão ser concedidas"'
  assert not misquoted(copied, turn)
  assert not misquoted('[1] apoia: "As medidas protetivas ... concedidas pelo juiz."', turn)
  assert misquoted('[1] apoia: "o juiz deve ouvir a criança antes de decidir"', turn)
  assert not misquoted("[1] apoia: medidas concedidas pelo juiz", turn)


def test_the_set_swaps_traced_questions_and_turns_thinking_on(tmp_path: Path) -> None:
  traced = _row(("user", TURN), ("assistant", ANSWER))
  plain = _row(("user", "Oi"), ("assistant", "Olá"))
  quoted = _row(("user", "Qual é o texto oficial?"), ("assistant", "Art. 19. As medidas… Fonte: x"))
  (tmp_path / BEFORE).mkdir(parents=True)
  lines = [json.dumps(row, ensure_ascii=False) for row in (traced, plain, quoted)]
  (tmp_path / BEFORE / "train.jsonl").write_text("\n".join(lines) + "\n")
  key = question("v23", [("user", TURN), ("assistant", ANSWER)]).id
  thought = {"role": "assistant", "content": ANSWER, "reasoning": "Questão: contato indireto."}
  trace = {"id": key, "label": "answer", "messages": [{"role": "user", "content": TURN}, thought]}
  (tmp_path / TARGET).mkdir(parents=True)
  topic = {**trace, "id": "topic-revogar-0"}  # an owner topic: no v2.3 row, added at the end
  traced_lines = [json.dumps(t, ensure_ascii=False) + "\n" for t in (trace, topic)]
  (tmp_path / TARGET / "traces.jsonl").write_text("".join(traced_lines))
  assert write_set(tmp_path) == 0
  written = [
    json.loads(line) for line in (tmp_path / TARGET / "train.jsonl").read_text().splitlines()
  ]
  assert written[0] == {"messages": trace["messages"], "chat_template_kwargs": THINKING}
  assert written[1] == plain and len(written) == len(traced_lines) + 1  # bare quote dropped
  assert written[-1] == written[0]
