"""Three models name the articles a question needs; the store supplies their exact text.

On baseline-v1 the chat's search showed only 40% of the articles the case references need, and
an answer that cites only what it is shown cannot do better (2026-12-03). Asked to name the
articles, three fast models without reasoning (DeepSeek V4.1 Flash, Gemma 4 31B, Qwen3.8 27B,
in parallel through OpenRouter) name most of the rest in about 1 s a question. The models only
point: every excerpt shown is the official text from the corpus or the Planalto index, so
citations stay bound to real law. Articles more models agree on come first, then articles a
single model named, then the chat's own hits, up to `MAX_HITS`: on baseline-v1 that shows 71% of
the needed case articles (was 40%) and 53% for OAB (was 14%). Without an OpenRouter key, or
when every model fails, the chat's own hits are returned unchanged.
"""

import hashlib
import json
import re
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agavus.config.settings import load_settings
from agavus.corpus.storage import CorpusStorage
from agavus.model import openrouter
from agavus.model.baseline_set import PROMPTS, TARGET, chat_hits, prompts, read
from agavus.model.chat_search import statute_names
from agavus.model.law_search import Hit, search, unique_hits
from agavus.model.sft_rules import article_number

PANEL = tuple(openrouter.MODELS.values())
# 15 excerpts of up to 1,200 characters keep the longest baseline prompt near 5,100 tokens, so a
# 700-token answer still fits the 6,144-token window (16 reached ~5,400).
MAX_HITS = 15
NAMED = 6  # articles each model may name
SYSTEM = (
  "Você é especialista em direito brasileiro. Dada uma pergunta, liste os artigos de lei que "
  f"fundamentam a resposta (até {NAMED}), do mais ao menos importante. Para cada um, dê a lei "
  "pelo número oficial (ex.: 'Lei 10.406/2002' para o Código Civil, 'Lei 13.105/2015' para o "
  "CPC, 'Lei 11.340/2006', 'Decreto-Lei 2.848/1940' para o Código Penal) e o número do artigo "
  "sem parágrafos (ex.: '1.659', '22'). Responda só JSON."
)
SCHEMA: dict[str, object] = {
  "type": "object",
  "properties": {
    "artigos": {
      "type": "array",
      "items": {
        "type": "object",
        "properties": {"lei": {"type": "string"}, "artigo": {"type": "string"}},
        "required": ["lei", "artigo"],
        "additionalProperties": False,
      },
    }
  },
  "required": ["artigos"],
  "additionalProperties": False,
}
NUMBER = re.compile(r"\d[\d.]*(?:-[A-Z])?")
NAMED_PROMPTS = Path("lab/eval/baseline-v1-named-prompts.jsonl")
type Named = list[tuple[str, str]]  # (law, article number) as a model wrote them


def number(written: str) -> str:
  """The article number in what a model wrote ('art. 22, III' -> '22', '1.659º' -> '1.659')."""
  found = NUMBER.search(written)
  return found.group(0).rstrip(".") if found else ""


def law(written: str) -> str:
  """'Lei nº 11.340/2006' -> 'Lei 11.340/2006', the way the corpus names its statutes."""
  return " ".join(written.replace("nº", "").replace("n.º", "").split())


def ranked(answers: Sequence[Named]) -> list[tuple[tuple[str, str], int]]:
  """Distinct (law, number) pairs with their votes: most models first, then best position."""
  votes: Counter[tuple[str, str]] = Counter()
  best: dict[tuple[str, str], int] = {}
  for named in answers:
    pairs = list(dict.fromkeys((law(a), number(b)) for a, b in named if number(b)))
    for position, pair in enumerate(pairs):
      votes[pair] += 1
      best[pair] = min(best.get(pair, position), position)
  return sorted(votes.items(), key=lambda item: (-item[1], best[item[0]]))


class NamedSearch:
  """The chat's search plus the articles a panel of models names for the question."""

  def __init__(
    self, data_dir: Path, hits: Callable[[str], Sequence[Hit]], cache: Path | None
  ) -> None:
    self._db, self._hits, self._cache = data_dir / "store/agathe.db", hits, cache
    self._storage = CorpusStorage(data_dir)
    self._names = statute_names(data_dir)

  def _ask(self, model: str, question: str) -> Named:
    try:
      _, raw = openrouter.ask(model, SYSTEM, question, SCHEMA)
    except (openrouter.Failure, ValueError, RuntimeError):
      return []  # a slow or failed model is skipped, never retried
    return [(str(a["lei"]), str(a["artigo"])) for a in json.loads(raw)["artigos"]]

  def named(self, question: str) -> list[Named]:
    """Each panel model's articles, cached on disk by question, prompt and panel."""
    key = hashlib.sha256(json.dumps([question, SYSTEM, PANEL]).encode()).hexdigest()[:24]
    path = self._cache / f"{key}.json" if self._cache else None
    if path and path.is_file():
      return [[(a, b) for a, b in named] for named in json.loads(path.read_text())]
    with ThreadPoolExecutor(len(PANEL)) as threads:
      answers = list(threads.map(lambda model: self._ask(model, question), PANEL))
    if path and any(answers):
      path.parent.mkdir(parents=True, exist_ok=True)
      path.write_text(json.dumps(answers, ensure_ascii=False))
    return answers

  def fetch(self, written_law: str, written_number: str) -> Hit | None:
    """The official text of one named article, from the corpus or the Planalto index."""
    if written_law in self._names:
      url, name = self._names[written_law]
      for candidate in (written_number, written_number + "º"):
        document = self._storage.load_text_by_origin_ref(f"{written_law}, art. {candidate}")
        if document is not None:
          found = article_number(document.origin_ref, document.text)
          return Hit(f"{url}, art. {candidate}", name, found, document.text)
      return None
    hits = search(self._db, f"{written_law} art. {written_number}", 1)
    same = hits and hits[0].number.rstrip("º").replace(".", "") == written_number.replace(".", "")
    return hits[0] if same else None

  def hits(self, question: str) -> list[Hit]:
    """Agreed articles first, then single-model articles, then the chat's own hits."""
    answers = self.named(question) if openrouter.has_key() else []
    found = [(self.fetch(*pair), votes) for pair, votes in ranked(answers)]
    agreed = [hit for hit, votes in found if hit is not None and votes > 1]
    single = [hit for hit, votes in found if hit is not None and votes == 1]
    return unique_hits([*agreed, *single, *self._hits(question)])[:MAX_HITS]


def main() -> int:
  """Write baseline-v1 prompts whose excerpts come from the named search, beside the old ones."""
  data = load_settings().data_dir
  finder = NamedSearch(data, chat_hits(data), data / "lab/named-search")
  rows = prompts(list(read(data / TARGET)), finder.hits)
  with (data / NAMED_PROMPTS).open("w", encoding="utf-8") as out:
    for row in rows:
      out.write(json.dumps(row, ensure_ascii=False) + "\n")
  print(f"{len(rows)} prompts -> {data / NAMED_PROMPTS} (old: {data / PROMPTS})")
  print(openrouter.spent())
  return 0


if __name__ == "__main__":
  sys.exit(main())
