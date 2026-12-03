"""Case answers keep the chat's excerpts, cite only those and need every review check."""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from agavus.model.baseline_set import Item
from agavus.model.cache_pool import Pool
from agavus.model.case import answers, situations
from agavus.model.law_search import Hit

QUESTION = "Uma mãe pede pensão.\n\nQuanto posso pedir?"
ITEMS = [
  Item(f"case-abc-0-{n}", "case-exam", "F", (("user", QUESTION),), "Lei 5.478, art. 4º")
  for n in range(2)
]
HIT = Hit("Lei 5.478/1968, art. 4º", "Lei 5.478/1968", "4º", "Art. 4º Ao despachar o pedido…")
ANSWER: dict[str, object] = {
  "resposta": "O juiz fixa alimentos provisórios; no seu caso, peça já na inicial.",
  "fontes": ["[1] Lei 5.478/1968, art. 4º."],  # teachers sometimes copy the excerpt number
}


def _hits(question: str) -> Sequence[Hit]:
  assert question == QUESTION
  return [HIT]


def _teacher(verdict: Mapping[str, object], answer: dict[str, object] = ANSWER) -> situations.Call:
  def call(judge: str, system: str, payload: str, *_: object) -> tuple[str, str]:
    assert judge in answers.WRITERS
    shown = json.loads(payload)["mensagem"]
    assert "[1] Lei 5.478/1968, art. 4º:" in shown and shown.endswith(QUESTION)
    return f"{judge}-model", json.dumps(answer if system == answers.ANSWER else verdict)

  return call


def _run(folder: Path, call: situations.Call) -> list[dict[str, object]]:
  return answers.run(ITEMS, Pool(folder, lambda _: None, answers.WORKERS), call, _hits)


def test_an_approved_answer_becomes_a_cited_dialogue(tmp_path: Path) -> None:
  approve = dict.fromkeys(answers.CHECKS, True) | {"motivo": "ok"}
  kept = _run(tmp_path, _teacher(approve))
  assert len(kept) == len(ITEMS)
  row = json.dumps(kept[0], ensure_ascii=False)
  assert '"role": "user", "content": "[1] Lei 5.478/1968, art. 4º:' in row
  assert row.endswith('peça já na inicial.\\n\\nFonte: Lei 5.478/1968, art. 4º."}]}')


def test_a_failed_check_or_an_unshown_source_drops_the_answer(tmp_path: Path) -> None:
  quoted_only = dict.fromkeys(answers.CHECKS, True) | {
    "aplica_aos_fatos": False,
    "motivo": "só cita",
  }
  assert _run(tmp_path / "review", _teacher(quoted_only)) == []
  approve = dict.fromkeys(answers.CHECKS, True) | {"motivo": "ok"}
  assert _run(tmp_path / "bare", _teacher(approve, {**ANSWER, "fontes": []})) == []
  unseen = {**ANSWER, "fontes": ["Código Civil, art. 1.694"]}
  assert _run(tmp_path / "unseen", _teacher(approve, unseen)) == []
