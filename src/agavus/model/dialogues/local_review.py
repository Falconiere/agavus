"""Local transcript review with a focused retry and a second check on legal support."""

import json
import re
from dataclasses import asdict, dataclass
from time import perf_counter

import httpx

from agavus.model.dialogues import review
from agavus.model.dialogues.evidence import Statutes
from agavus.model.dialogues.journal import Journal, encoded
from agavus.model.dialogues.review import Grade, Review
from agavus.model.dialogues.scenarios import DAILY, Scenario


@dataclass(frozen=True)
class LocalGrade(Grade):
  """Keep the original ratings and Inkling's separate check of legal support."""

  atende: bool
  incerto: bool = False

  @property
  def passed(self) -> bool:
    return self.atende and super().passed


def accepted(grade: Grade, *, everyday: bool) -> bool:
  """The numeric naturalness threshold applies to conversation. Legal support is semantic."""
  if everyday:
    return grade.passed
  confirmed = not isinstance(grade, LocalGrade) or grade.atende
  return confirmed and grade.continuidade and grade.adequacao >= review.MIN_GRADE


@dataclass(frozen=True)
class Transcript:
  """The local judge can read the entire interaction, the rubric and public exemplars."""

  case: Scenario
  laws: Statutes
  answers: list[str]

  def context(self, index: int) -> list[tuple[str, str]]:
    return [(t.user, a) for t, a in zip(self.case.turns[:index], self.answers[:index], strict=True)]

  def example(self, index: int) -> dict[str, str]:
    turn = self.case.turns[index]
    return {
      "pergunta": turn.user,
      "resposta_proposta": self.answers[index],
      "exemplo_adequado": self.laws.exemplar(turn),
    }


@dataclass(frozen=True)
class Response:
  content: str
  seconds: float
  input_tokens: int
  output_tokens: int
  complete: bool


def _ask(instruction: str, limit: int, schema: dict[str, object] | None = None) -> Response:
  body: dict[str, object] = {
    "model": review.INKLING,
    "stream": False,
    "think": False,
    "messages": [{"role": "user", "content": instruction}],
    "options": {
      "seed": 0,
      "temperature": 0,
      "num_ctx": 8192,
      "num_predict": limit,
      "num_thread": 12,
    },
  }
  if schema is not None:
    body["format"] = schema
  start = perf_counter()
  with httpx.Client(base_url=review.OLLAMA, timeout=240, trust_env=False) as client:
    data = client.post("/api/chat", json=body).raise_for_status().json()
  return Response(
    data["message"]["content"],
    perf_counter() - start,
    data["prompt_eval_count"],
    data["eval_count"],
    data["done_reason"] == "stop",
  )


def _focused(transcript: Transcript, index: int) -> str:
  prompt = (
    review.LOCAL_RUBRIC
    + review.RUBRIC
    + "\nLeia o histórico e avalie APENAS o último turno. Devolva uma entrada em turnos.\n"
    + encoded({"histórico": transcript.context(index), "último_turno": transcript.example(index)})
  )
  reply = _ask(prompt, 1200, review._schema(1))
  if not reply.complete:
    raise ValueError("incomplete focused Inkling review")
  grade = review.grades(reply.content, 1)[0]
  return encoded([asdict(grade), reply.seconds, reply.input_tokens, reply.output_tokens])


def parse_review(raw: str) -> Review:
  data = json.loads(raw)
  return Review(
    tuple(LocalGrade(**item) if "atende" in item else Grade(**item) for item in data["turns"]),
    data["seconds"],
    data["input_tokens"],
    data["output_tokens"],
  )


def _batch(transcript: Transcript) -> str:
  try:
    return encoded(asdict(review.inkling(transcript.case, transcript.laws, transcript.answers)))
  except (ValueError, TypeError, KeyError):
    return "focused"


def numeric(transcript: Transcript, journal: Journal, key: str) -> Review:
  """If a multi-turn JSON response is incomplete, grade each turn with its real history."""
  first = journal.cached(key + "/batch", lambda: _batch(transcript))
  if first != "focused":
    return parse_review(first)
  turns = []
  seconds, received, generated = 0.0, 0, 0
  for index in range(len(transcript.answers)):

    def one(i: int = index) -> str:
      return _focused(transcript, i)

    grade, elapsed, n_in, n_out = json.loads(journal.cached(f"{key}/focused/{index}", one))
    turns.append(Grade(**grade))
    seconds += elapsed
    received += n_in
    generated += n_out
  return Review(tuple(turns), seconds, received, generated)


def _assessment(transcript: Transcript, index: int, evidence: str) -> str:
  fields: dict[str, object] = dict(transcript.example(index))
  if transcript.case.turns[index].action == "citar":
    instruction = (
      "Leia a pergunta e o histórico. O trecho proposto traz informação concreta suficiente "
      "para atender ao pedido específico? Para uma pergunta sobre em que algo consiste, uma "
      "caracterização ou exemplos concretos pertinentes podem bastar. Exija a enumeração "
      "completa somente quando o pedido exigir todos os itens. Mencionar o tema ou um efeito "
      "jurídico diferente do pedido é insuficiente. A referência é um exemplo. Responda "
      "apenas SIM, NÃO ou INCERTO.\n"
    )
  else:
    fields["comentário_do_professor"] = evidence
    instruction = (
      "Uma pessoa fez a pergunta abaixo. A resposta proposta atende ao pedido? "
      "Responda apenas SIM, NÃO ou INCERTO. Uma citação correta precisa responder "
      "ao conteúdo específico da pergunta.\n"
    )
  if index:
    fields["histórico"] = transcript.context(index)
  prompt = instruction + json.dumps(fields, ensure_ascii=False)
  reply = _ask(prompt, 512)
  token = re.match(r"(sim|não|incerto)\b", reply.content.strip().strip("*").casefold())
  if reply.complete and token:
    return encoded([token[1], reply.seconds, reply.input_tokens, reply.output_tokens])
  choices = ["sim", "não", "incerto"]
  schema: dict[str, object] = {
    "type": "object",
    "properties": {"decisao": {"type": "string", "enum": choices}},
    "required": ["decisao"],
    "additionalProperties": False,
  }
  retry = _ask(prompt + "\nDevolva o veredito no campo decisao.", 1536, schema)
  decision = "incerto"
  if retry.complete:
    try:
      value = json.loads(retry.content)
    except json.JSONDecodeError:
      value = None
    if isinstance(value, dict) and value.get("decisao") in choices:
      decision = value["decisao"]
  return encoded(
    [
      decision,
      reply.seconds + retry.seconds,
      reply.input_tokens + retry.input_tokens,
      reply.output_tokens + retry.output_tokens,
    ]
  )


def reconcile(journal: Journal, key: str, first: Review, transcript: Transcript) -> Review:
  """Every turn gets the numeric rubric. A passing legal reply also needs semantic confirmation."""
  if transcript.case.group == DAILY:
    return first
  checked: list[Grade] = []
  seconds, tokens_in, tokens_out = first.seconds, first.input_tokens, first.output_tokens
  for i, grade in enumerate(first.turns):
    if not accepted(grade, everyday=False):
      checked.append(grade)
      continue

    def decide(index: int = i, rating: Grade = grade) -> str:
      return _assessment(transcript, index, rating.evidencia)

    decision, spent, received, generated = json.loads(journal.cached(f"{key}/turn/{i}", decide))
    checked.append(
      LocalGrade(**asdict(grade), atende=decision == "sim", incerto=decision == "incerto")
    )
    seconds += spent
    tokens_in += received
    tokens_out += generated
  return Review(tuple(checked), seconds, tokens_in, tokens_out)
