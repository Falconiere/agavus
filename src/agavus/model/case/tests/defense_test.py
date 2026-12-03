"""Defence dialogues: the accused asks about each training situation and Agathe defends him."""

import json
from pathlib import Path

from agavus.model.case import answers, defense
from agavus.model.law_search import Hit

SITUATION = "Uma medida protetiva afastou o pai do lar e suspendeu as visitas aos filhos."
QUESTION = "Fui acusado de algo que não fiz. Como volto a ver meus filhos?"
LMP = "Lei nº 11.340, de 7 de agosto de 2006"
HIT = Hit("lmp, art. 19", LMP, "19", "Art. 19. … § 3º O juiz poderá … rever aquelas já concedidas…")
ROWS: list[dict[str, object]] = [
  {"situacao": SITUATION, "area": "M", "leis": ["Lei 11.340/2006, art. 19"], "split": "train"},
  {"situacao": "Outra.", "area": "F", "leis": [], "split": "exam"},
]
ROWS = [{**row, "chunk": "abc", "perguntas": []} for row in ROWS]
DEFENDS = {
  "resposta": "Peça ao juiz a revisão da medida (art. 19, § 3º) e cumpra-a enquanto isso.",
  "fontes": [f"{LMP}, art. 19"],
}


def _call(who: str, system: str, payload: str, *_: object) -> tuple[str, str]:
  asked, judge = json.loads(payload), who
  assert judge in answers.WRITERS
  if system == defense.ASK:
    assert asked["situacao"] == SITUATION
    return judge, json.dumps({"perguntas": [QUESTION]})
  shown = asked["mensagem"]
  assert f"[1] {LMP}, art. 19:" in shown and shown.endswith(f"{SITUATION}\n\n{QUESTION}")
  if system == defense.ANSWER:
    return judge, json.dumps(DEFENDS)
  assert system == defense.REVIEW
  return judge, json.dumps(dict.fromkeys(defense.STYLE.checks, True) | {"motivo": "defende"})


def test_the_accused_asks_and_a_reviewed_defence_is_kept(tmp_path: Path) -> None:
  rows = defense.situations(ROWS)
  assert [row["id"] for row in rows] == ["defense-abc-0"]
  kept = defense.run(rows, tmp_path, _call, lambda question: [HIT], lambda _: None)
  assert len(kept) == 1
  row = json.dumps(kept[0], ensure_ascii=False)
  assert f'{QUESTION}"}}, {{"role": "assistant", "content": "Peça ao juiz' in row
  assert row.endswith(f'Fonte: {LMP}, art. 19."}}]}}')
