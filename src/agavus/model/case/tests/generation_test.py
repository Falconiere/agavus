"""Local name finding keeps only real names; situations need both reviewers and no leaks."""

import json
from pathlib import Path

from agavus.model.case import names, redact, situations

SITUATION = {
  "situacao": "Um genitor pede revisão das visitas depois de uma medida protetiva.",
  "area": "M",
  "perguntas": [
    {"perspectiva": "pessoa protegida", "texto": "A medida protetiva vale para as visitas?"},
    {"perspectiva": "pessoa requerida", "texto": "Posso pedir para rever as visitas?"},
  ],
  "leis": ["Lei 11.340/2006, art. 22"],
}


def test_candidate_lines_are_unique_and_name_like() -> None:
  lines = names.candidate_lines(["Juíza Helena Brito\nsem nomes aqui\nJuíza Helena Brito"])
  assert lines == ["Juíza Helena Brito"]


def test_only_names_present_in_the_text_are_kept() -> None:
  answer = '```json\n{"nomes": ["Helena Brito", "Pessoa Inventada", "[GENITOR]", "Ana"]}\n```'
  assert names.parse(answer, "Assinado por Helena Brito, Juíza de Direito") == ["Helena Brito"]
  assert names.parse("not json", "x") == []
  assert names.role("Helena Brito", "Helena Brito, Juíza de Direito") == "[MAGISTRADO]"
  assert names.role("Marcos Dias", "testemunha Marcos Dias compareceu") == "[PESSOA]"


def test_detection_is_cached(tmp_path: Path) -> None:
  calls: list[str] = []

  def ask(text: str) -> str:
    calls.append(text)
    return '{"nomes": ["Helena Brito"]}'

  def quiet(index: int, total: int) -> None:
    assert index <= total

  texts = ["Assinado por Helena Brito, Juíza de Direito"]
  first = names.detect(texts, ask, tmp_path / "cache.jsonl", quiet)
  again = names.detect(texts, ask, tmp_path / "cache.jsonl", quiet)
  assert first == again == {"Helena Brito": "[MAGISTRADO]"} and len(calls) == 1


def _teacher(approve: bool) -> situations.Call:
  def call(
    judge: str, system: str, payload: str, schema: dict[str, object], model: str | None
  ) -> tuple[str, str]:
    if system == situations.GENERATE:
      return f"{judge}-model", json.dumps({"situacoes": [SITUATION]})
    verdict = dict.fromkeys(situations.CRITERIA, approve) | {"id": 0, "motivo": "ok"}
    return f"{judge}-model", json.dumps({"avaliacoes": [verdict]})

  return call


def test_both_reviewers_must_approve_everything(tmp_path: Path) -> None:
  redactor = redact.redactor({"Helena Brito": "[JUÍZA]"})
  items = [situations.Item(id=f"c{i}", note=f"n{i}", text="trecho") for i in range(3)]
  kept = situations.run(items, tmp_path / "yes", _teacher(True), redactor, lambda _: None)
  assert len(kept) == len(items) and {k["split"] for k in kept} <= {"exam", "train"}
  generators = {json.loads(p.read_text())["generator"] for p in (tmp_path / "yes").glob("*.json")}
  assert generators == {"Qwen-model", "Grok-model", "Muse-model"}  # the three take turns
  assert situations.run(items, tmp_path / "no", _teacher(False), redactor, lambda _: None) == []


def test_generated_text_with_a_name_is_dropped() -> None:
  redactor = redact.redactor({"Helena Brito": "[JUÍZA]"})
  leaky = {**SITUATION, "situacao": "Helena Brito decidiu o caso."}
  assert situations.valid(SITUATION, redactor) and not situations.valid(leaky, redactor)


def test_a_note_always_lands_in_the_same_split() -> None:
  assert {situations.split("note-a") for _ in range(5)} == {situations.split("note-a")}
