"""Compare Agathe and BGE on identical passage candidates and run local chat inference."""

from collections.abc import Sequence
from dataclasses import dataclass

from torch import Tensor

from agavus.model.agathe import AgatheModel, framed
from agavus.model.dialogues.scenarios import DAILY
from agavus.model.dialogues.session import History
from agavus.model.generation import greedy_answer
from agavus.model.law_search import Hit
from agavus.model.passages import Extractor, best_passage, quoted
from agavus.model.sft import prompt, render_turns
from agavus.model.sft_context import NOT_FOUND
from agavus.model.tokenizer import encode
from agavus.server.api import LOOPED

YES = "sim"
NO = "não"
ACTIONS = {"citar": "A", "esclarecer": "B", "abster": "C"}
HISTORY_CHARS = 160
PASSAGE_CHARS = 1400


def dialogue_query(earlier: History, question: str) -> str:
  """Keep the current question and the prior speakers visible within both rankers' windows."""
  if not earlier:
    return question
  context = [f"{role}: {text[:HISTORY_CHARS]}" for role, text in earlier[-4:]]
  return question + "\nConversa anterior:\n" + "\n".join(context)


def action_question(query: str) -> str:
  return (
    f"{query}\nO que cabe fazer? A: citar a lei. B: pedir esclarecimento. "
    "C: abster por falta de evidência. Responda com a letra."
  )


def _logits(model: AgatheModel, question: str) -> Tensor:
  ids = framed(model.tokenizer, prompt(question))[:-1][-model.config.context :]
  return model.extend(ids, 0, [])


def selection_question(question: str, passage: str) -> str:
  """A binary passage task, with the same prompt in supervision and inference."""
  return (
    f"Trecho público: {passage[:PASSAGE_CHARS]}\nPergunta: {question}\n"
    "Esse trecho responde? Diga sim ou não."
  )


@dataclass(frozen=True)
class AgatheRanker:
  model: AgatheModel

  def scores(self, question: str, passages: Sequence[str]) -> list[float]:
    """First-token log odds for sim versus não. Both alternatives must be single tokens."""
    model = self.model
    yes, no = (encode(model.tokenizer, text) for text in (YES, NO))
    if len(yes) != 1 or len(no) != 1:
      raise ValueError("selector requires single-token sim/não")
    found = []
    for passage in passages:
      logits = _logits(model, selection_question(question, passage))
      found.append(float(logits[yes[0]] - logits[no[0]]))
    return found


@dataclass(frozen=True)
class Candidate:
  model: AgatheModel
  extractor: Extractor
  legal: str

  def respond(self, group: str, history: History) -> str:
    *earlier, (_, question) = history
    prefix = render_turns(earlier) + prompt(question)
    if group == DAILY:
      answer, looped = greedy_answer(self.model, prefix)
      return answer + (LOOPED if looped else "")
    if self.legal == "chat":
      # The currently served extractor searches only the final question (server.api.reply).
      return self.extractor.answer(question)[0]
    query = dialogue_query(earlier, question)
    logits = _logits(self.model, action_question(query))
    action = max(ACTIONS, key=lambda a: float(logits[encode(self.model.tokenizer, ACTIONS[a])[0]]))
    if action == "abster":
      return NOT_FOUND
    if action == "esclarecer":
      return "Você pode dizer qual trecho ou documento quer consultar?"
    hits = self.extractor.finder.hits(query)
    return self.rank(question, hits, earlier)

  def rank(self, question: str, hits: Sequence[Hit], earlier: History) -> str:
    query = dialogue_query(earlier, question)
    ranker = AgatheRanker(self.model) if self.legal == "agathe" else self.extractor.reranker
    return quoted(best_passage(query, hits, ranker))
