"""Only answers that match the official key and pass review become training dialogues."""

import json
from pathlib import Path

from agavus.model import oab_dialogues
from agavus.model.case.situations import Call
from agavus.model.oab import Question

QUESTION = Question(
  id="2018-25_12",
  exam="2018-25",
  year=2018,
  area="CIVIL",
  statement="Sobre a guarda compartilhada, assinale a correta.",
  options=("a", "b", "c", "d"),
  answer="C",
  nullified=False,
)


def _teacher(letter: str, approve: bool, seen: list[str]) -> Call:
  def call(
    name: str, prompt: str, sent: str, shape: dict[str, object], pinned: str | None
  ) -> tuple[str, str]:
    seen.append(sent)
    if prompt == oab_dialogues.ANSWER:
      body = {"resposta": letter, "explicacao": "Art. 1.584 do CC.", "artigos": ["CC art. 1.584"]}
      return f"{name}-m", json.dumps(body)
    verdict = {"correta": approve, "fundamentada": approve, "motivo": "ok"}
    return f"{name}-m", json.dumps(verdict)

  return call


def _retrieve(question: str) -> list[str]:
  return ["planalto: Art. 1.584. A guarda, unilateral ou compartilhada..."]


def test_a_matching_reviewed_answer_becomes_a_dialogue(tmp_path: Path) -> None:
  seen: list[str] = []
  kept = oab_dialogues.run(
    [QUESTION], tmp_path, _teacher("C", True, seen), _retrieve, lambda _: None
  )
  assert len(kept) == 1
  messages = kept[0]["messages"]
  assert isinstance(messages, list)
  reply = str(messages[1]["content"])
  assert reply.startswith("Resposta: (C) c") and "Art. 1.584" in reply
  assert "gabarito" not in json.loads(seen[0])  # the teacher answers blind
  assert "Art. 1.584. A guarda" in seen[0]  # with the retrieved statute


def test_wrong_letter_or_failed_review_is_dropped(tmp_path: Path) -> None:
  wrong = oab_dialogues.run(
    [QUESTION], tmp_path / "w", _teacher("A", True, []), _retrieve, lambda _: None
  )
  rejected = oab_dialogues.run(
    [QUESTION], tmp_path / "r", _teacher("C", False, []), _retrieve, lambda _: None
  )
  assert wrong == [] and rejected == []
  record = json.loads((tmp_path / "w" / f"{QUESTION.id}.json").read_text())
  assert record["matches_key"] is False and "review" not in record


def test_cached_questions_are_not_asked_again(tmp_path: Path) -> None:
  seen: list[str] = []
  oab_dialogues.run([QUESTION], tmp_path, _teacher("C", True, seen), _retrieve, lambda _: None)
  oab_dialogues.run([QUESTION], tmp_path, _teacher("C", True, seen), _retrieve, lambda _: None)
  assert len(seen) == len(["answer", "review"])  # asked only on the first run
