"""Three models name the articles a question needs; the store supplies their exact text.

On baseline-v1 the chat's search showed only 40% of the articles the case references need, and
an answer that cites only what it is shown cannot do better (2026-12-03). Asked to name the
articles, three fast models without reasoning (DeepSeek V4.1 Flash, Gemma 4 31B, Qwen3.8 27B,
in parallel through OpenRouter) name most of the rest in about 1 s a question, reading the last
few turns so a follow-up keeps its subject; a second round, shown what the first found, names
what a complete answer still lacks. The models only point: every excerpt shown is the official
text from the corpus, the Planalto index or the articles the leak check withholds from training,
so citations stay bound to real law. The research store's search by meaning and the chat's own
hits fill in. Excerpts are budgeted by characters (`shown`); docs/evals.md has the numbers.
Without an OpenRouter key, or when every model fails, the chat's and meaning hits are shown.
"""

import hashlib
import json
import re
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from agavus.config.settings import load_settings
from agavus.corpus.storage import CorpusStorage
from agavus.model import openrouter, precedents
from agavus.model.baseline_set import PROMPTS, TARGET, chat_hits, prompt_row, read
from agavus.model.chat_search import statute_names
from agavus.model.law_search import (
  EMENTA,
  Hit,
  _folded,
  labeled,
  law_names,
  named_articles,
  search,
)
from agavus.model.planalto import FIXED, SITE, load_withheld
from agavus.model.sft_context import CONTEXT_CHARS, QUESTION, WHOLE, cited
from agavus.model.sft_rules import article_number
from agavus.retrieve import research

PANEL = tuple(openrouter.MODELS.values())
# The whole prompt is budgeted by characters: the longest baseline prompt with 15 excerpts was
# 17,493 characters (about 5,100 tokens), so a 900-token answer fits the chat's 7,168-token
# window; the chat trims by exact tokens when it does not (`server.gemma.request`).
# The first FULL excerpts keep up to 1,200 characters and later ones SHORT, so more articles fit
# (baseline-v1 case 88% -> 92%, OAB 86% -> 89%, 2026-12-03).
CHARS = 17_500
FULL = 8
SHORT = 300
MEANING = 10  # statute passages the research store's meaning search returns
MEANING_FIRST = 3  # of those, shown right after the agreed articles (dialogue 93% -> 100%)
NAMED = 8  # articles each model may name
# Naming the main article alone missed the ones it depends on (Maria da Penha arts. 5, 7, 19, 20,
# 24-A); asking for definitions and procedure too raised case recall from 81% to 93% (2026-12-03).
SYSTEM = (
  "Você é especialista em direito brasileiro. Dada uma pergunta, liste os artigos de lei que "
  f"fundamentam uma resposta completa (até {NAMED}), do mais ao menos importante: o artigo "
  "principal, os que definem os conceitos que ele usa (por exemplo, as formas de violência) e "
  "os que regulam o procedimento (concessão, revisão, prisão, descumprimento e suas "
  "consequências). "
)
FORMAT = (
  "Para cada um, dê a lei pelo número oficial (ex.: 'Lei 10.406/2002' para o Código Civil, "
  "'Lei 13.105/2015' para o CPC, 'Lei 11.340/2006', 'Decreto-Lei 2.848/1940' para o Código "
  "Penal) e o número do artigo sem parágrafos (ex.: '1.659', '22'). Responda só JSON."
)
SYSTEM += FORMAT
# The second pass sees what the first found and names what a complete answer still lacks.
AGAIN = (
  "Você é especialista em direito brasileiro. Uma pergunta já tem os artigos de lei listados "
  f"como encontrados. Liste os que ainda faltam para uma resposta completa (até {NAMED}), do "
  "mais ao menos importante: as normas de direito material que regem o instituto em discussão, "
  "as regras de processo e de prova aplicáveis, as garantias constitucionais em jogo e os "
  "artigos de outras leis a que os encontrados remetem. Não repita os encontrados. "
) + FORMAT

EARLIER = 4  # earlier turns the panel sees, so a follow-up ("e se ele descumprir?") has a subject
TURN_CHARS = 600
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
# Laws the panel and references name by code or abbreviation (accents folded), by number.
CONSTITUTION = "Constituição Federal"
CONSTITUTION_URL = SITE + FIXED[0]  # the index names the Constitution by its url
CODES = {
  "lindb": "Decreto-Lei 4.657/1942",
  "lei de introducao as normas do direito brasileiro": "Decreto-Lei 4.657/1942",
  "codigo de processo civil": "Lei 13.105/2015",
  "cpc": "Lei 13.105/2015",
  "codigo de processo penal": "Decreto-Lei 3.689/1941",
  "cpp": "Decreto-Lei 3.689/1941",
  "codigo de defesa do consumidor": "Lei 8.078/1990",
  "cdc": "Lei 8.078/1990",
  "codigo civil": "Lei 10.406/2002",
  "cc": "Lei 10.406/2002",
  "codigo penal": "Decreto-Lei 2.848/1940",
  "cp": "Decreto-Lei 2.848/1940",
  "estatuto da crianca e do adolescente": "Lei 8.069/1990",
  "eca": "Lei 8.069/1990",
  "lei maria da penha": "Lei 11.340/2006",
  "constituicao": CONSTITUTION,
  "cf": CONSTITUTION,
}
NUMBERED = r"(?:lei(?: complementar)?|decreto-lei)\s+(?:n\s*[º°o.]*\s*)?(\d{1,3}(?:\.?\d{3})*)"
LAW_NAME = rf"\b{NUMBERED}|\b({'|'.join(CODES)})\b"
LAW = re.compile(LAW_NAME)
NAMED_PROMPTS = Path("lab/eval/baseline-v1-named-prompts.jsonl")
type Named = list[tuple[str, str]]  # (law, article number) as a model wrote them
type Turns = Sequence[tuple[str, str]]  # (role, text) before the question


def number(written: str) -> str:
  """The article number in what a model wrote ('art. 22, III' -> '22', '1.659º' -> '1.659')."""
  found = NUMBER.search(written)
  return found.group(0).rstrip(".") if found else ""


def law(written: str) -> str:
  """'Lei nº 11.340/2006' -> 'Lei 11.340/2006', the way the corpus names its statutes."""
  return " ".join(written.replace("nº", "").replace("n.º", "").split())


def canonical(written: str) -> str:
  """'CPC' or 'Código de Processo Civil' -> 'Lei 13.105/2015'; a numbered law as `law` gives it."""
  found = LAW.search(_folded(" ".join(written.split())))
  return CODES[found.group(2)] if found and found.group(2) else law(written)


def law_key(written: str) -> str:
  """Which law, written any way: 'Lei nº 10.406, de 10 de janeiro de 2002' or 'CC' -> '10406',
  the Constitution -> 'cf', unknown -> ''."""
  found = LAW.search(_folded(canonical(written)))
  if found is None:
    return ""
  return found.group(1).replace(".", "") if found.group(1) else "cf"


def asked(question: str, earlier: Turns) -> str:
  """What the panel reads: the last few turns, then the question (dialogue recall 50% -> 83%)."""
  shown = [f"{'Pessoa' if r == 'user' else 'Agathe'}: {t[:TURN_CHARS]}" for r, t in earlier]
  if not shown:
    return question
  return "Conversa até aqui:\n" + "\n".join(shown[-EARLIER:]) + f"\n\nPergunta atual: {question}"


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


def article_of(hit: Hit) -> tuple[str, str]:
  """Which article a hit is, however its source cites it (corpus, index or research store);
  a precedent is known by its name ('STJ, Súmula 542')."""
  if hit.number == WHOLE:
    return hit.name, WHOLE
  return law_key(hit.name), hit.number.removesuffix("º").replace("º-", "-").replace(".", "")


def shown(
  hits: Iterable[Hit], turns: Turns = (), budget: int = CHARS, full: int = CONTEXT_CHARS
) -> list[Hit]:
  """Hits in order, each article once, FULL at up to `full` characters and then SHORT, while the
  prompt `with_context` writes (with the conversation's `turns`) stays within `budget`."""
  kept: dict[tuple[str, str], Hit] = {}
  used = sum(len(text) for _, text in turns) + len(QUESTION)
  for hit in hits:
    limit = full if len(kept) < FULL else SHORT
    text = hit.text if len(hit.text) <= limit else hit.text[:limit].rstrip() + "…"
    size = len(f"[{len(kept) + 1}] {cited(hit)}:\n{text}\n\n")
    if article_of(hit) in kept or used + size > budget:
      continue
    kept[article_of(hit)] = replace(hit, text=text)
    used += size
  return list(kept.values())


def meaning_hits(data_dir: Path) -> Callable[[str], list[Hit]]:
  """The research store's statute search by meaning (curated statutes first, then all Planalto
  law; `research.nearest`), as hits named like the index's; no hits without the encoder."""
  encoder = research.index_encoder(data_dir)
  if encoder is None:
    return lambda _: []
  table = research.encoder_table(data_dir, encoder)
  names = law_names(data_dir / "store/agathe.db")
  scope = research.Scope(kinds=("statute",), limit=MEANING)

  def find(question: str) -> list[Hit]:
    found = (
      meaning_hit(p.origin, p.text, names)
      for p in research.nearest(table, encoder, question[:2000], scope)
    )
    return [hit for hit in found if hit is not None]

  return find


def meaning_hit(origin: str, text: str, names: dict[str, str]) -> Hit | None:
  """A research passage as an excerpt: '<law url>, art. 22 · 2' is article 22 of that law; a
  passage of a whole law (its preamble, no article) is the law's ementa, kept only when the law's
  name is known (2026-12-04: one came out labelled ', art. <url>')."""
  origin = origin.split(" · ", 1)[0]  # fragments: "…, art. 22 · 2"
  law, _, number = origin.rpartition(", art. ")
  if law:
    return Hit(origin, names.get(law, law), number, text)
  return Hit(origin, names[origin], EMENTA, text) if origin in names else None


def withheld(data_dir: Path, db: Path) -> dict[tuple[str, str], Hit]:
  """Articles the leak check keeps out of training and of the index (Código Penal arts. 129 and
  147-B, CPC art. 497, which quote or echo the exam statutes), by law key and number."""
  names = law_names(db)
  found = {}
  for row in load_withheld(data_dir):
    name = names.get(row["url"], row["url"])
    number = article_number(row["origin_ref"], row["text"])
    found[law_key(name), number] = Hit(row["origin_ref"], name, number, row["text"])
  return found


class NamedSearch:
  """The chat's search plus the articles a panel of models names for the question."""

  budget = CHARS  # characters `shown` may fill; DPO prompts use a smaller one
  full = CONTEXT_CHARS  # characters the first FULL excerpts keep; the MacBook chat keeps more
  # The OpenRouter panel that names articles; off when the chat's own research step (Gemma 4
  # on the MacBook, server/research.py) names them instead (owner, 2026-12-05: no OpenRouter).
  panel = True

  def __init__(
    self,
    data_dir: Path,
    hits: Callable[[str], Sequence[Hit]],
    cache: Path | None,
    meaning: Callable[[str], Sequence[Hit]] = lambda _: [],
    precedents: Callable[[str], Sequence[Hit]] = lambda _: [],
  ) -> None:
    self._db, self._hits, self._cache = data_dir / "store/agathe.db", hits, cache
    self._meaning, self._precedents = meaning, precedents
    self._storage = CorpusStorage(data_dir)
    self._names = statute_names(data_dir)
    self._domain = {law_key(name): name for name in self._names}
    self._withheld = withheld(data_dir, self._db)

  def _ask(self, model: str, system: str, question: str) -> Named:
    try:
      _, raw = openrouter.ask(model, system, question, SCHEMA)
    except (openrouter.Failure, ValueError, RuntimeError):
      return []  # a slow or failed model is skipped, never retried
    return [(str(a["lei"]), str(a["artigo"])) for a in json.loads(raw)["artigos"]]

  def named(self, question: str, system: str = SYSTEM) -> list[Named]:
    """Each panel model's articles, cached on disk by question, prompt and panel."""
    key = hashlib.sha256(json.dumps([question, system, PANEL]).encode()).hexdigest()[:24]
    path = self._cache / f"{key}.json" if self._cache else None
    if path and path.is_file():
      return [[(a, b) for a, b in named] for named in json.loads(path.read_text())]
    if not openrouter.has_key():  # cache only: lab builds reuse the panel's answers for free
      return [[] for _ in PANEL]
    with ThreadPoolExecutor(len(PANEL)) as threads:
      answers = list(threads.map(lambda model: self._ask(model, system, question), PANEL))
    if path and any(answers):
      path.parent.mkdir(parents=True, exist_ok=True)
      path.write_text(json.dumps(answers, ensure_ascii=False))
    return answers

  def fetch(self, written_law: str, written_number: str) -> Hit | None:
    """The official text of one named article, from the corpus or else the Planalto index.

    The law may be written by code ('CPC') and the number without its dot ('1584'). The corpus
    holds only part of some statutes (the Civil Code's family book), so a miss there falls back
    to Planalto, which has the rest (OAB civil questions, 2026-12-03)."""
    named, numbers = canonical(written_law), named_articles(f"art. {written_number}")
    if not numbers:
      return None
    if named == CONSTITUTION:
      found = (labeled(self._db, CONSTITUTION_URL, number) for number in numbers)
      return next((hit for hit in found if hit is not None), None)
    corpus = self._domain.get(law_key(named))
    if corpus is not None:
      url, name = self._names[corpus]
      for candidate in numbers:
        document = self._storage.load_text_by_origin_ref(f"{corpus}, art. {candidate}")
        if document is not None:
          found_number = article_number(document.origin_ref, document.text)
          return Hit(f"{url}, art. {candidate}", name, found_number, document.text)
    hits = search(self._db, f"{named} art. {numbers[0]}", 1)
    # Words alone can rank another law's article with the same number first (Lei 6.015 art. 56
    # missing, Lei 10.257 art. 56 came back): both law and number must match.
    if hits and hits[0].number in numbers and law_key(hits[0].name) == law_key(named):
      return hits[0]
    key = law_key(named)
    return next((self._withheld[key, n] for n in numbers if (key, n) in self._withheld), None)

  def whole(self, hit: Hit) -> Hit:
    """The whole official article for a meaning hit, which is one fragment of it ('…, art. 19 ·
    2'): shown alone, the chat quoted the fragment and stopped mid-sentence (2026-12-04)."""
    if hit.number in {EMENTA, WHOLE}:
      return hit
    try:
      found = self.fetch(hit.name, hit.number)
    except (ValueError, KeyError):
      return hit
    return found if found is not None and len(found.text) >= len(hit.text) else hit

  def by_meaning(self, query: str, limit: int = 5) -> list[Hit]:
    """The best few whole articles by meaning (the chat's research tool `search_law`)."""
    return [self.whole(hit) for hit in self._meaning(query)[:limit]]

  def precedents(self, query: str, limit: int = 5) -> list[Hit]:
    """The closest STF/STJ precedents (the research tool `search_precedents`)."""
    return list(self._precedents(query))[:limit]

  def _fetched(self, answers: Sequence[Named]) -> list[tuple[Hit, int]]:
    """The panel's articles the store holds, best ranked first, with their votes."""
    found = [(self.fetch(*pair), votes) for pair, votes in ranked(answers)]
    return [(hit, votes) for hit, votes in found if hit is not None]

  def hits(self, question: str, earlier: Turns = ()) -> list[Hit]:
    """Agreed articles, close STF/STJ precedents, the best few by meaning, single-model
    articles, the second pass's, the chat's own hits and the rest by meaning, within the
    character budget (`shown`)."""
    meaning = [self.whole(hit) for hit in self._meaning(question)]
    cases = list(self._precedents(question))
    if not self.panel or not (openrouter.has_key() or self._cache):
      found = [*self._hits(question), *cases, *meaning]
      return shown(found, [*earlier, ("user", question)], self.budget, self.full)
    text = asked(question, earlier)
    first = self._fetched(self.named(text))
    listed = "\n".join(f"- {hit.name}, art. {hit.number}" for hit, _ in first) or "- nenhum"
    more = self._fetched(self.named(f"{text}\n\nArtigos encontrados:\n{listed}", AGAIN))
    ordered = [hit for hit, votes in first if votes > 1] + cases + meaning[:MEANING_FIRST]
    ordered += [hit for hit, votes in first if votes == 1]
    ordered += [hit for hit, votes in more if votes > 1] + [
      hit for hit, votes in more if votes == 1
    ]
    found = [*ordered, *self._hits(question), *meaning]
    return shown(found, [*earlier, ("user", question)], self.budget, self.full)


def panel_search(data: Path, cache: Path | None = None) -> NamedSearch:
  """The chat's full search: the panel's articles, close precedents and meaning hits. `cache`
  keeps the panel's answers on disk (lab runs); the chat passes none."""
  return NamedSearch(data, chat_hits(data), cache, meaning_hits(data), precedents.lookup(data))


def lab_search(data: Path, budget: int = CHARS, full: int = CONTEXT_CHARS) -> NamedSearch:
  """`panel_search` for lab builds: the panel's answers cached on disk, with their own budget
  (characters in all) and `full` (characters the first excerpts keep)."""
  finder = panel_search(data, data / "lab/named-search")
  finder.budget, finder.full = budget, full
  return finder


def main(argv: Sequence[str] = sys.argv[1:]) -> int:
  """Write baseline-v1 prompts whose excerpts come from the named search, beside the old ones;
  an argument names another output file under the data folder."""
  data = load_settings().data_dir
  target = data / (argv[0] if argv else NAMED_PROMPTS)
  finder = panel_search(data, data / "lab/named-search")
  rows = [
    prompt_row(item, finder.hits(item.messages[-1][1], item.messages[:-1]))
    for item in read(data / TARGET)
  ]
  with target.open("w", encoding="utf-8") as out:
    for row in rows:
      out.write(json.dumps(row, ensure_ascii=False) + "\n")
  print(f"{len(rows)} prompts -> {target} (old: {data / PROMPTS})")
  print(openrouter.spent())
  return 0


if __name__ == "__main__":
  sys.exit(main())
