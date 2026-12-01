"""Turn OAB questions into explained, verified training dialogues.

For each training-side question: retrieve the closest statute passages from the unified store,
let one teacher answer blind (letter, explanation citing articles), keep it only when the letter
matches the official key, and have another teacher confirm the explanation is right and grounded.
Outdated questions (e.g. written under the 1973 CPC) fail the key check and drop out. Results are
cached per question, so a rerun only does missing work.
"""

import json
from collections.abc import Callable
from pathlib import Path

from agavus.model.cache_pool import Pool, run_cached
from agavus.model.case.situations import TEACHERS, Call, json_object
from agavus.model.oab import LETTERS, Question

WORKERS = 4
ANSWER = (
  "Você é professor de cursinho para a OAB. Responda à questão de múltipla escolha. Use os trechos "
  "de lei fornecidos quando forem pertinentes e cite os artigos que fundamentam a resposta. "
  "Explique em 2 a 5 frases em português do Brasil, de forma clara para um leigo. Responda só JSON."
)
REVIEW = (
  "Avalie a explicação dada para a questão da OAB, cujo gabarito oficial é informado. Responda "
  "correta (a explicação está juridicamente certa e leva ao gabarito) e fundamentada (os artigos "
  "citados existem e sustentam a resposta), com um motivo curto. Responda só JSON."
)
type Retrieve = Callable[[str], list[str]]


def answer_schema() -> dict[str, object]:
  return {
    "type": "object",
    "properties": {
      "resposta": {"type": "string", "enum": list(LETTERS)},
      "explicacao": {"type": "string"},
      "artigos": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["resposta", "explicacao", "artigos"],
    "additionalProperties": False,
  }


def review_schema() -> dict[str, object]:
  return {
    "type": "object",
    "properties": {
      "correta": {"type": "boolean"},
      "fundamentada": {"type": "boolean"},
      "motivo": {"type": "string"},
    },
    "required": ["correta", "fundamentada", "motivo"],
    "additionalProperties": False,
  }


def dialogue(question: Question, explanation: str) -> dict[str, object]:
  """The training row: the question as asked, then the official answer and its explanation."""
  option = question.options[LETTERS.index(question.answer)]
  reply = f"Resposta: ({question.answer}) {option.strip()}\n\n{explanation.strip()}"
  return {
    "messages": [
      {"role": "user", "content": question.prompt()},
      {"role": "assistant", "content": reply},
    ]
  }


def process(
  question: Question, teacher: str, reviewer: str, call: Call, retrieve: Retrieve
) -> dict[str, object]:
  """One question end to end; the record keeps every step for auditing."""
  context = retrieve(question.prompt())
  payload = json.dumps(
    {"questao": question.prompt(), "trechos_de_lei": context}, ensure_ascii=False
  )
  model, raw = call(teacher, ANSWER, payload, answer_schema(), TEACHERS[teacher])
  answer = json_object(raw)
  record: dict[str, object] = {
    "id": question.id,
    "area": question.area,
    "teacher": model,
    "answer": answer,
    "key": question.answer,
    "matches_key": answer.get("resposta") == question.answer,
  }
  if not record["matches_key"]:
    return record
  check = json.dumps(
    {
      "questao": question.prompt(),
      "gabarito": question.answer,
      "explicacao": answer.get("explicacao"),
    },
    ensure_ascii=False,
  )
  reviewed_by, verdict = call(reviewer, REVIEW, check, review_schema(), TEACHERS[reviewer])
  review = json_object(verdict)
  record.update(reviewer=reviewed_by, review=review)
  if review.get("correta") is True and review.get("fundamentada") is True:
    record["dialogue"] = dialogue(question, str(answer.get("explicacao", "")))
  return record


def run(
  items: list[Question], folder: Path, call: Call, retrieve: Retrieve, report: Callable[[str], None]
) -> list[dict[str, object]]:
  """Process uncached questions four at a time (teacher and reviewer rotate); return all kept
  dialogues from the cache."""
  names = list(TEACHERS)

  def work(index: int, question: Question) -> dict[str, object]:
    teacher, reviewer = names[index % len(names)], names[(index + 1) % len(names)]
    return process(question, teacher, reviewer, call, retrieve)

  records = run_cached(items, lambda q: q.id, work, Pool(folder, report, WORKERS))
  kept: list[dict[str, object]] = []
  for record in records:
    found = record.get("dialogue")
    if isinstance(found, dict):
      kept.append(found)
  return kept
