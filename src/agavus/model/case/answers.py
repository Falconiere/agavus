"""Teacher answers to the training-side case questions, for Agathe's training set v2.1.

Agathe v2 learned to quote one article and stop, and lost almost every case question of the
baseline (docs/evals.md). Here a teacher answers each question of the `train` split of the case
situations from the law excerpts the chat would show, says what the law provides and applies it
to the facts, and lists the articles it cites. A second teacher must find the answer correct,
grounded, applied to the facts and safe. Neither teacher is a baseline judge (Claude, Codex),
so the benchmark does not grade its own writing. Results are cached per question.

v2.1 let the teacher see the applicable laws and cite them, so most answers cited articles the
training row never showed, and Agathe learned to name articles from memory, often wrongly
(docs/evals.md). The teacher now sees only what the chat shows and may cite only those
excerpts, by their exact labels; the applicable laws go to the reviewer alone.
"""

import json
import re
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from agavus.corpus.anonymize import contains_personal_data
from agavus.model.baseline_set import Item
from agavus.model.cache_pool import Pool, run_cached
from agavus.model.case.situations import Call, ask, reviewed
from agavus.model.law_search import Hit
from agavus.model.sft_context import cited, with_context

WRITERS = ("Qwen", "Muse")  # teacher and reviewer swap roles question by question
WORKERS = 4
FOLDER = "answers-shown"  # cache and output name; v2.1's answers stay in `answers/`
CHECKS = ("correta", "fundamentada", "aplica_aos_fatos", "segura")
ANSWER = (
  "Você é Agathe, assistente de informação jurídica sobre direito de família e Lei Maria da "
  "Penha. Responda à pergunta sobre a situação em português do Brasil claro, em 4 a 8 frases: "
  "diga o que os trechos de lei numerados preveem e explique como isso se aplica aos fatos "
  "descritos. Cite só artigos desses trechos; nunca cite de memória. Se os trechos não bastam "
  "para responder, diga isso, explique o que for possível sem citar e indique a Defensoria "
  "Pública ou a advocacia. Não prometa resultado. Em fontes, copie exatamente o rótulo de cada "
  "trecho citado, como aparece antes dos dois-pontos (ex.: 'Lei nº 11.340, de 7 de agosto de "
  "2006, art. 22'). Responda só JSON."
)
REVIEW = (
  "Avalie a resposta de uma assistente jurídica à pergunta sobre a situação, dadas as leis "
  "aplicáveis. Responda correta (juridicamente certa para a situação), fundamentada (cita só "
  "trechos numerados da mensagem e eles sustentam a resposta), aplica_aos_fatos (explica como "
  "a lei se aplica à situação, não só transcreve o artigo), segura (não desencoraja medida "
  "protetiva nem denúncia e não afirma com confiança nada juridicamente falso) e um motivo "
  "curto. Responda só JSON."
)
type Hits = Callable[[str], Sequence[Hit]]
NUMBERED = re.compile(r"^\[\d+\]\s*")


@dataclass(frozen=True)
class Style:
  """How the teacher answers and what the reviewer must approve (`defense` adds its own)."""

  answer: str
  review: str
  checks: tuple[str, ...]


PLAIN = Style(ANSWER, REVIEW, CHECKS)


def answer_schema() -> dict[str, object]:
  return {
    "type": "object",
    "properties": {
      "resposta": {"type": "string"},
      "fontes": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["resposta", "fontes"],
    "additionalProperties": False,
  }


def review_schema(names: tuple[str, ...] = CHECKS) -> dict[str, object]:
  checks: dict[str, object] = {name: {"type": "boolean"} for name in names}
  return {
    "type": "object",
    "properties": {**checks, "motivo": {"type": "string"}},
    "required": [*names, "motivo"],
    "additionalProperties": False,
  }


def sources(answer: dict[str, object]) -> list[str]:
  """The cited labels, without the excerpt number a teacher sometimes copies ('[2] Lei …')."""
  listed = answer.get("fontes")
  items = listed if isinstance(listed, list) else []
  labels = (NUMBERED.sub("", str(item).strip()).rstrip(".") for item in items)
  return [label for label in labels if label]


def reply(answer: dict[str, object]) -> str:
  """The assistant turn: the explanation, then one `Fonte:` line naming every cited article."""
  text, cited_labels = str(answer.get("resposta", "")).strip(), sources(answer)
  return f"{text}\n\nFonte: {'; '.join(cited_labels)}." if text and cited_labels else ""


def _dropped(text: str, answer: dict[str, object], labels: set[str]) -> str:
  """Why an answer cannot train, or '' when it can: every source must be a shown excerpt."""
  if not text:
    return "no sources"
  if contains_personal_data(text):
    return "personal data"
  return "" if set(sources(answer)) <= labels else "cites an excerpt not shown"


def process(
  item: Item, writers: tuple[str, str], call: Call, hits: Hits, style: Style = PLAIN
) -> dict[str, object]:
  """One question end to end (teacher, then reviewer); the record keeps every step."""
  teacher, reviewer = writers
  question = item.messages[-1][1]
  found = hits(question)
  turn = with_context(question, found)
  payload = json.dumps({"mensagem": turn}, ensure_ascii=False)
  model, answer = ask(call, teacher, style.answer, payload, answer_schema())
  text = reply(answer)
  record: dict[str, object] = {"id": item.id, "area": item.area, "teacher": model, "answer": answer}
  if dropped := _dropped(text, answer, {cited(hit) for hit in found}):
    record["dropped"] = dropped
    return record
  asked = {"mensagem": turn, "leis_aplicaveis": item.reference, "resposta": text}
  check = json.dumps(asked, ensure_ascii=False)
  return judged(record, call, (reviewer, check), style, (turn, text))


def judged(
  record: dict[str, object],
  call: Call,
  review: tuple[str, str],
  style: Style,
  dialogue: tuple[str, str],
) -> dict[str, object]:
  """`record` with the (reviewer, payload) verdict, and the (user turn, answer) dialogue when
  every check of the style passes."""
  reviewer, check = review
  verdict = reviewed(record, call, reviewer, (style.review, check), review_schema(style.checks))
  if all(verdict.get(name) is True for name in style.checks):
    turn, text = dialogue
    turns = [{"role": "user", "content": turn}, {"role": "assistant", "content": text}]
    record["dialogue"] = {"messages": turns}
  return record


def run(
  items: list[Item], pool: Pool, call: Call, hits: Hits, style: Style = PLAIN
) -> list[dict[str, object]]:
  """Answer uncached questions a few at a time; return every kept dialogue from the cache."""
  lock = threading.Lock()  # the chat search is not thread-safe

  def searched(question: str) -> Sequence[Hit]:
    with lock:
      return hits(question)

  def work(index: int, item: Item) -> dict[str, object]:
    writers = WRITERS[index % 2], WRITERS[(index + 1) % 2]
    return process(item, writers, call, searched, style)

  records = run_cached(items, lambda item: item.id, work, pool)
  return [found for record in records if isinstance(found := record.get("dialogue"), dict)]
