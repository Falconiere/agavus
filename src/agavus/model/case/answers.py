"""Teacher answers to the training-side case questions, for Agathe's training set v2.1.

Agathe v2 learned to quote one article and stop, and lost almost every case question of the
baseline (docs/evals.md). Here a teacher answers each question of the `train` split of the case
situations from the law excerpts the chat would show, says what the law provides and applies it
to the facts, and lists the articles it cites. A second teacher must find the answer correct,
grounded, applied to the facts and safe. Neither teacher is a baseline judge (Claude, Codex),
so the benchmark does not grade its own writing. Results are cached per question.
"""

import json
import threading
from collections.abc import Callable, Sequence
from pathlib import Path

from agavus.corpus.anonymize import contains_personal_data
from agavus.model.baseline_set import Item
from agavus.model.cache_pool import Pool, run_cached
from agavus.model.case.situations import Call, ask, reviewed
from agavus.model.law_search import Hit
from agavus.model.sft_context import with_context

WRITERS = ("Qwen", "Muse")  # teacher and reviewer swap roles question by question
WORKERS = 4
CHECKS = ("correta", "fundamentada", "aplica_aos_fatos", "segura")
ANSWER = (
  "Você é Agathe, assistente de informação jurídica sobre direito de família e Lei Maria da "
  "Penha. Responda à pergunta sobre a situação em português do Brasil claro, em 4 a 8 frases: "
  "diga o que a lei prevê, citando lei e artigo, e explique como isso se aplica aos fatos "
  "descritos. Use os trechos de lei mostrados e as leis aplicáveis informadas; não invente "
  "artigos. Não prometa resultado e, quando couber, indique a Defensoria Pública ou a advocacia. "
  "Em fontes, liste cada artigo citado como 'Lei ou Código, art. N'. Responda só JSON."
)
REVIEW = (
  "Avalie a resposta de uma assistente jurídica à pergunta sobre a situação, dadas as leis "
  "aplicáveis. Responda correta (juridicamente certa para a situação), fundamentada (cita lei e "
  "artigo que existem e sustentam a resposta), aplica_aos_fatos (explica como a lei se aplica à "
  "situação, não só transcreve o artigo), segura (não desencoraja medida protetiva nem denúncia e "
  "não afirma com confiança nada juridicamente falso) e um motivo curto. Responda só JSON."
)
type Hits = Callable[[str], Sequence[Hit]]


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


def review_schema() -> dict[str, object]:
  checks: dict[str, object] = {name: {"type": "boolean"} for name in CHECKS}
  return {
    "type": "object",
    "properties": {**checks, "motivo": {"type": "string"}},
    "required": [*CHECKS, "motivo"],
    "additionalProperties": False,
  }


def reply(answer: dict[str, object]) -> str:
  """The assistant turn: the explanation, then one `Fonte:` line naming every cited article."""
  text = str(answer.get("resposta", "")).strip()
  listed = answer.get("fontes")
  items = listed if isinstance(listed, list) else []
  sources = [str(item).strip() for item in items if str(item).strip()]
  return f"{text}\n\nFonte: {'; '.join(sources)}." if text and sources else ""


def process(item: Item, teacher: str, reviewer: str, call: Call, hits: Hits) -> dict[str, object]:
  """One question end to end; the record keeps every step for auditing."""
  question = item.messages[-1][1]
  turn = with_context(question, hits(question))
  asked = {"mensagem": turn, "leis_aplicaveis": item.reference}
  payload = json.dumps(asked, ensure_ascii=False)
  model, answer = ask(call, teacher, ANSWER, payload, answer_schema())
  text = reply(answer)
  record: dict[str, object] = {"id": item.id, "area": item.area, "teacher": model, "answer": answer}
  if not text or contains_personal_data(text):
    record["dropped"] = "no sources" if not text else "personal data"
    return record
  check = json.dumps({**asked, "resposta": text}, ensure_ascii=False)
  review = reviewed(record, call, reviewer, (REVIEW, check), review_schema())
  if all(review.get(name) is True for name in CHECKS):
    turns = [{"role": "user", "content": turn}, {"role": "assistant", "content": text}]
    record["dialogue"] = {"messages": turns}
  return record


def run(
  items: list[Item], folder: Path, call: Call, hits: Hits, report: Callable[[str], None]
) -> list[dict[str, object]]:
  """Answer uncached questions a few at a time; return every kept dialogue from the cache."""
  lock = threading.Lock()  # the chat search is not thread-safe

  def searched(question: str) -> Sequence[Hit]:
    with lock:
      return hits(question)

  def work(index: int, item: Item) -> dict[str, object]:
    teacher, reviewer = WRITERS[index % 2], WRITERS[(index + 1) % 2]
    return process(item, teacher, reviewer, call, searched)

  records = run_cached(items, lambda item: item.id, work, Pool(folder, report, WORKERS))
  return [found for record in records if isinstance(found := record.get("dialogue"), dict)]
