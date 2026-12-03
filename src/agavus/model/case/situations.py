"""Turn redacted case chunks into generic, two-sided legal situations with Qwen, Grok and Muse.

Each chunk goes to one generator (the three take turns); the other two review every situation.
A situation survives only if both reviewers approve all criteria and the leak gate finds no
name or identifier in what was generated. Results are cached per chunk, so a rerun only does
missing work. Notes are split into exam and training by a hash of the note, never by chunk.
"""

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from agavus.corpus.anonymize import contains_personal_data
from agavus.model.cache_pool import Pool, run_cached
from agavus.model.case.redact import Redactor

# Generator/reviewer -> model id (None = the reviewer default in review_batch.MODELS).
TEACHERS: dict[str, str | None] = {
  "Qwen": None,
  "Grok": None,
  "Muse": "muse-spark-1.3",
  "Codex": None,
}
EXAM_SHARE = 5  # one note in five goes to the exam
MIN_REVIEWERS = 2
WORKERS = 4  # one chunk per teacher at a time
CRITERIA = ("realista", "neutra", "sem_identificacao", "respondivel", "area_correta")
PERSPECTIVES = ("genitor", "genitora", "pessoa protegida", "pessoa requerida", "neutra")
GENERATE = (
  "Você cria material de estudo para Agathe, assistente de direito de família e da Lei Maria da "
  "Penha no TJDFT. Recebe um trecho de processo real em que nomes já viraram papéis entre "
  "colchetes. Extraia até 3 situações jurídicas gerais que qualquer pessoa poderia viver. Para "
  "cada uma: 'situacao' (2 a 3 frases genéricas, sem nomes, datas exatas, lugares, números ou "
  "detalhes que identifiquem alguém); 'area' ('F' família ou 'M' violência doméstica e medidas "
  "protetivas); 'perguntas': 2 a 4 perguntas de leigo em português do Brasil, cada uma com "
  "'perspectiva' (genitor, genitora, pessoa protegida, pessoa requerida ou neutra), cobrindo os "
  "dois lados quando houver conflito e, em 'M', sempre a pessoa protegida; 'leis': artigos que "
  "respondem (ex.: 'Lei 11.340/2006, art. 22'). Não tome partido. Sem conteúdo jurídico útil, "
  "devolva lista vazia. Responda só JSON."
)
REVIEW = (
  "Avalie cada situação gerada a partir de um processo real de família ou da Lei Maria da Penha. "
  "Para cada id, responda verdadeiro ou falso: realista (situação plausível no TJDFT), neutra "
  "(não favorece nenhum lado; em violência doméstica não minimiza a proteção), sem_identificacao "
  "(nenhum nome, data exata, lugar ou detalhe que identifique pessoas), respondivel (as leis "
  "citadas respondem às perguntas) e area_correta. Explique em motivo. Responda só JSON."
)
type Call = Callable[[str, str, str, dict[str, object], str | None], tuple[str, str]]


@dataclass(frozen=True)
class Item:
  """One chunk to process: hashed chunk id, hashed note id and redacted text."""

  id: str
  note: str
  text: str


def split(note: str) -> str:
  """'exam' or 'train', stable per note so one note never feeds both."""
  return "exam" if int(hashlib.sha256(note.encode()).hexdigest(), 16) % EXAM_SHARE == 0 else "train"


def _string_list(kind: str) -> dict[str, object]:
  return {"type": "array", "items": {"type": kind}}


def generation_schema() -> dict[str, object]:
  question = {
    "type": "object",
    "properties": {
      "perspectiva": {"type": "string", "enum": list(PERSPECTIVES)},
      "texto": {"type": "string"},
    },
    "required": ["perspectiva", "texto"],
    "additionalProperties": False,
  }
  situation = {
    "type": "object",
    "properties": {
      "situacao": {"type": "string"},
      "area": {"type": "string", "enum": ["F", "M"]},
      "perguntas": {"type": "array", "items": question},
      "leis": _string_list("string"),
    },
    "required": ["situacao", "area", "perguntas", "leis"],
    "additionalProperties": False,
  }
  return {
    "type": "object",
    "properties": {"situacoes": {"type": "array", "items": situation}},
    "required": ["situacoes"],
    "additionalProperties": False,
  }


def review_schema() -> dict[str, object]:
  fields: dict[str, object] = {"id": {"type": "integer"}, "motivo": {"type": "string"}}
  fields.update({name: {"type": "boolean"} for name in CRITERIA})
  row = {
    "type": "object",
    "properties": fields,
    "required": ["id", *CRITERIA, "motivo"],
    "additionalProperties": False,
  }
  return {
    "type": "object",
    "properties": {"avaliacoes": {"type": "array", "items": row}},
    "required": ["avaliacoes"],
    "additionalProperties": False,
  }


def json_object(raw: str) -> dict[str, object]:
  """A model's JSON answer, tolerating a Markdown code fence."""
  text = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
  data = json.loads(text)
  if not isinstance(data, dict):
    raise ValueError("expected a JSON object")
  return data


def ask(
  call: Call, who: str, system: str, payload: str, schema: dict[str, object]
) -> tuple[str, dict[str, object]]:
  """One teacher call with that teacher's model: (served model, its JSON answer)."""
  model, raw = call(who, system, payload, schema, TEACHERS.get(who))  # OpenRouter names: None
  return model, json_object(raw)


def reviewed(
  record: dict[str, object],
  call: Call,
  who: str,
  prompt: tuple[str, str],
  schema: dict[str, object],
) -> dict[str, object]:
  """A reviewer's verdict on (system, payload), noted in `record` with the reviewing model."""
  model, review = ask(call, who, *prompt, schema)
  record.update(reviewer=model, review=review)
  return review


def valid(situation: object, redactor: Redactor) -> bool:
  """Shape is right and nothing generated leaks a name or identifier."""
  if not isinstance(situation, dict):
    return False
  questions = situation.get("perguntas")
  if situation.get("area") not in {"F", "M"} or not isinstance(questions, list) or not questions:
    return False
  if not all(isinstance(q, dict) and q.get("perspectiva") in PERSPECTIVES for q in questions):
    return False
  text = json.dumps(situation, ensure_ascii=False)
  return not redactor.leaks(text) and not contains_personal_data(text)


def reviewers(generator: str) -> list[str]:
  return [name for name in TEACHERS if name != generator]


def process(item: Item, generator: str, call: Call, redactor: Redactor) -> dict[str, object]:
  """Generate with one teacher, review with the other two; return the full cached record."""
  served, raw = call(
    generator,
    GENERATE,
    json.dumps({"trecho": item.text}, ensure_ascii=False),
    generation_schema(),
    TEACHERS[generator],
  )
  found = json_object(raw).get("situacoes", [])
  situations = [s for s in found if valid(s, redactor)] if isinstance(found, list) else []
  record: dict[str, object] = {
    "chunk": item.id,
    "note": item.note,
    "split": split(item.note),
    "generator": served,
    "situations": situations,
    "reviews": {},
  }
  if not situations:
    return record
  payload = json.dumps([{"id": i, **s} for i, s in enumerate(situations)], ensure_ascii=False)
  reviews: dict[str, object] = {}
  for judge in reviewers(generator):
    model, answer = call(judge, REVIEW, payload, review_schema(), TEACHERS[judge])
    reviews[model] = json_object(answer).get("avaliacoes", [])
  record["reviews"] = reviews
  return record


def accepted(record: dict[str, object]) -> list[dict[str, object]]:
  """Situations every reviewer approved on every criterion."""
  situations = record.get("situations")
  reviews = record.get("reviews")
  if (
    not isinstance(situations, list)
    or not isinstance(reviews, dict)
    or len(reviews) < MIN_REVIEWERS
  ):
    return []
  keep: list[dict[str, object]] = []
  for index, situation in enumerate(situations):
    verdicts = [
      next((row for row in rows if isinstance(row, dict) and row.get("id") == index), None)
      for rows in reviews.values()
      if isinstance(rows, list)
    ]
    if len(verdicts) == len(reviews) and all(
      isinstance(v, dict) and all(v.get(name) is True for name in CRITERIA) for v in verdicts
    ):
      keep.append({**situation, "split": record["split"], "chunk": record["chunk"]})
  return keep


def run(
  items: list[Item], folder: Path, call: Call, redactor: Redactor, report: Callable[[str], None]
) -> list[dict[str, object]]:
  """Process every item not cached yet (generators rotate, several at a time), then gather the
  accepted situations from the whole cache."""
  names = list(TEACHERS)

  def work(index: int, item: Item) -> dict[str, object]:
    return process(item, names[index % len(names)], call, redactor)

  records = run_cached(items, lambda item: item.id, work, Pool(folder, report, WORKERS))
  return [s for record in records for s in accepted(record)]
