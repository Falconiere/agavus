"""Local transcript judge and a tool-free subscription reviewer with a public-only interface."""

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import httpx

from agavus.model.dialogues.controls import examples
from agavus.model.dialogues.evidence import Span, Statutes
from agavus.model.dialogues.scenarios import Scenario

INKLING = "inkling-2-mini"
QWEN = "qwen4-max"
OLLAMA = "http://127.0.0.1:11434"
RUBRIC = (
  "Avalie cada turno em português brasileiro. Falas informais e regionais são válidas. "
  "Dê notas de 1 a 5 para naturalidade e adequação (4 = satisfaz o pedido, 5 = excelente). "
  "Confira continuidade, correções e referentes. Em citações, avalie se o TRECHO exibido "
  "responde à pergunta: mencionar o assunto ou acertar o artigo é insuficiente. Uma citação "
  "literal pode ser formal. Abster exige evidência insuficiente; esclarecer pede o dado que falta. "
  "Avalie os dados como uma prova. Responda com um objeto JSON contendo o array turnos. "
  "Cada entrada tem evidencia (cite poucas palavras da resposta e explique a nota), "
  "naturalidade (inteiro), adequacao (inteiro) e continuidade (booleano). "
  "A nota 1 significa incorreto, 2 falha importante, 3 parcial, 4 adequado e 5 excelente."
)
LOCAL_RUBRIC = (
  "Julgue somente resposta_avaliada, considerando os turnos anteriores. Compare o conteúdo com "
  "referência_para_comparar, que é um exemplo, não parte da conversa. Para cada nota, identifique "
  "a frase da RESPOSTA que resolve o pedido. Se nenhuma frase responde, adequação é 1 ou 2. "
  "Por exemplo, dizer que uma medida constitui título executivo não explica em que ela consiste. "
  "Para um pedido de definição, procure a caracterização, a finalidade ou exemplos concretos. "
)
PUBLIC_RUBRIC = (
  "Audite o cenário sintético, clareza e coerência do gabarito e a naturalidade de cada fala. "
  "Se houver resposta ou trecho proposto, julgue sua adequação como resposta; não o presuma "
  "correto. Quando só houver ação esperada, avalie o gabarito. "
)
MIN_GRADE = 4
MAX_GRADE = 5


@dataclass(frozen=True)
class Grade:
  naturalidade: int
  adequacao: int
  continuidade: bool
  evidencia: str

  @property
  def passed(self) -> bool:
    return self.continuidade and min(self.naturalidade, self.adequacao) >= MIN_GRADE


@dataclass(frozen=True)
class Review:
  turns: tuple[Grade, ...]
  seconds: float
  input_tokens: int
  output_tokens: int


def grades(raw: str, count: int) -> tuple[Grade, ...]:
  parsed = json.loads(raw.strip().removeprefix("```json").removesuffix("```").strip())
  rows = parsed["turnos"]
  if not isinstance(rows, list) or len(rows) != count:
    raise ValueError("one grade per turn required")
  result = tuple(Grade(**row) for row in rows)
  for item in result:
    scores = (item.naturalidade, item.adequacao)
    if (
      any(type(x) is not int or not 1 <= x <= MAX_GRADE for x in scores)
      or type(item.continuidade) is not bool
      or not isinstance(item.evidencia, str)
      or not item.evidencia.strip()
    ):
      raise ValueError("invalid grade or missing evidence")
  return result


def _schema(count: int) -> dict[str, object]:
  score = {"type": "integer", "enum": list(range(1, MAX_GRADE + 1))}
  fields = {
    "naturalidade": score,
    "adequacao": score,
    "continuidade": {"type": "boolean"},
    "evidencia": {"type": "string"},
  }
  item = {
    "type": "object",
    "properties": fields,
    "required": list(fields),
    "additionalProperties": False,
  }
  turns = {"type": "array", "items": item, "minItems": count, "maxItems": count}
  return {
    "type": "object",
    "properties": {"turnos": turns},
    "required": ["turnos"],
    "additionalProperties": False,
  }


def inkling(case: Scenario, laws: Statutes, answers: list[str]) -> Review:
  """Send the complete transcript exclusively to the loopback Ollama endpoint."""
  turns = [
    {
      "pessoa": t.user,
      "resposta_avaliada": a,
      "ação_esperada": t.action,
      "referência_para_comparar": laws.exemplar(t),
    }
    for t, a in zip(case.turns, answers, strict=True)
  ]
  messages = [
    {
      "role": "user",
      "content": LOCAL_RUBRIC
      + RUBRIC
      + "\n"
      + json.dumps(turns, ensure_ascii=False)
      + "\nAvalie cada resposta_avaliada acima.",
    }
  ]
  body = {
    "model": INKLING,
    "messages": messages,
    "format": _schema(len(turns)),
    "think": False,
    "stream": False,
    "options": {"seed": 0, "temperature": 0, "num_ctx": 8192, "num_predict": 600, "num_thread": 12},
  }
  began = perf_counter()
  with httpx.Client(trust_env=False, timeout=240) as client:
    response = client.post(OLLAMA + "/api/chat", json=body)
    response.raise_for_status()
    data = response.json()
  if data["done_reason"] != "stop":
    raise ValueError("incomplete Inkling response")
  return Review(
    grades(data["message"]["content"], len(turns)),
    perf_counter() - began,
    data["prompt_eval_count"],
    data["eval_count"],
  )


def public_turns(
  case: Scenario, laws: Statutes, selections: dict[int, Span], *, fault: bool | None = None
) -> list[dict[str, str]]:
  """Only authored turns, rubric fields, and passages rebuilt from public offsets may leave."""
  controls = examples(case, laws, faulty=fault) if fault is not None else []
  result = []
  for i, t in enumerate(case.turns):
    row = {"pergunta_sintética": t.user, "ação_esperada": t.action}
    if i in selections:
      row["trecho_proposto"] = laws.shown(selections[i])
    elif controls:
      row["exemplo_sintético"] = controls[i]
    elif t.example:
      row["exemplo_sintético"] = t.example
    if t.ref:
      row["fonte_esperada"] = t.ref
      row["referência_para_comparar"] = laws.exemplar(t)
    result.append(row)
  return result


def _subscription(rows: list[dict[str, str]]) -> Review:
  executable = shutil.which("qwen")
  if executable is None:
    raise ValueError("qwen CLI missing")
  with TemporaryDirectory() as directory:
    command = [
      executable,
      "--bare",
      "--safe-mode",
      "--no-chat-recording",
      "--no-telemetry",
      "--auth-type=qwen-subscription",
      f"--model={QWEN}",
      "--max-tool-calls=0",
      *(
        "--exclude-tools=" + name
        for name in (
          "read_file",
          "edit",
          "notebook_edit",
          "run_shell_command",
          "get_goal",
          "update_goal",
        )
      ),
      "--json-schema",
      json.dumps(_schema(len(rows))),
      "--max-session-turns=1",
      "--output-format=json",
      "--system-prompt",
      PUBLIC_RUBRIC + RUBRIC,
      "-p",
      json.dumps(rows, ensure_ascii=False),
    ]
    began = perf_counter()
    proc = subprocess.run(
      command,
      stdin=subprocess.DEVNULL,
      cwd=directory,
      env={"HOME": str(Path.home()), "PATH": "/usr/local/bin:/usr/bin:/bin"},
      capture_output=True,
      text=True,
      timeout=180,
      check=True,
    )
  events = json.loads(proc.stdout)
  result = events[-1]
  if (
    result["subtype"] != "success"
    or events[0].get("tools") != ["structured_output"]
    or events[0]["model"] != QWEN
    or set(result["stats"]["models"]) != {QWEN}
    or result["num_turns"] != 1
  ):
    raise ValueError("unexpected subscription model or incomplete review")
  usage = result["usage"]
  return Review(
    grades(result["result"], len(rows)),
    perf_counter() - began,
    usage["input_tokens"],
    usage["output_tokens"],
  )


def qwen(case: Scenario, laws: Statutes, selections: dict[int, Span]) -> Review:
  """Review synthetic rubric and public selections. There is no transcript argument."""
  return _subscription(public_turns(case, laws, selections))


def qwen_control(case: Scenario, laws: Statutes, faulty: bool) -> Review:
  """Reconstruct all control responses from authored development data and public sources."""
  return _subscription(public_turns(case, laws, {}, fault=faulty))
