"""Articles the chat may quote: the domain statutes by meaning, then all Planalto law by words.

The Planalto index leaves the exam statutes out (Lei 11.340, 12.318, 13.058, 14.994 and the
Civil Code) so the language-model exam stays clean. The chat takes those from the product's
corpus instead, ranked by the product's E5 statute search, and cites them by their Planalto
url and name like every other article. Training never reads this module: retrieval only
shows text to the reader.
"""

from pathlib import Path

from agavus.corpus import db as corpus_db
from agavus.corpus.statutes import STATUTES
from agavus.corpus.storage import CorpusStorage
from agavus.model.law_search import Hit, has_index, search, unique_hits
from agavus.model.passages import LMP, MEASURE, Extractor, definition_subject, overview_law
from agavus.model.planalto import PLANALTO_DIR, SITE
from agavus.model.reranker import load_reranker
from agavus.model.sft_rules import article_number, law_card
from agavus.retrieve.dense import search_statutes
from agavus.retrieve.encoder import Encoder, load_encoder

# Articles taken from each side: the domain statutes and the whole Planalto index. On the
# retrieval DEV set (2026-11-28) 8 domain articles put a relevant one among the hits for 34 of
# 40 questions (3: 31), and quoted answers went from 22 to 25 correct, 6 to 4 wrong.
DOMAIN_HITS = 8
PLANALTO_HITS = 3


def statute_names(data_dir: Path) -> dict[str, tuple[str, str]]:
  """Each statute's corpus name ('Lei 11.340/2006') → (Planalto url, citable name).

  The citable name comes from the statute's Planalto capture; without one, the corpus name.
  """
  folder = data_dir / PLANALTO_DIR
  names = {}
  for ref in STATUTES:
    capture = folder / "sources" / f"{ref.url.removeprefix(SITE)}.html"
    card = law_card(ref.url, capture.read_bytes()) if capture.is_file() else None
    names[ref.name] = (ref.url, ref.name if card is None else card.name)
  return names


class ChatSearch:
  """Domain statutes from the corpus (when present) and Planalto articles from the index."""

  def __init__(
    self, data_dir: Path, db: Path, storage: CorpusStorage | None, encoder: Encoder | None
  ) -> None:
    self._db, self._storage, self._encoder = db, storage, encoder
    self._names = statute_names(data_dir)

  def _domain(self, question: str) -> list[Hit]:
    if self._storage is None:
      return []
    found = []
    for hit in search_statutes(self._storage, question, DOMAIN_HITS, self._encoder):
      document = self._storage.load_text_by_origin_ref(hit.origin_ref)
      law, _, number = hit.origin_ref.partition(", art. ")
      if document is None or law not in self._names:
        continue
      url, name = self._names[law]
      text = document.text
      found.append(Hit(f"{url}, art. {number}", name, article_number(hit.origin_ref, text), text))
    return found

  def _definitions(self, question: str) -> list[Hit]:
    """Fetch the cited overview directly from the local statute collection."""
    if self._storage is None:
      return []
    articles: tuple[str, ...]
    if MEASURE.fullmatch(definition_subject(question)):
      source, articles = LMP, ("19", "22")
    else:
      law = overview_law(question)
      if law is None:
        return []
      source = next((name for name in self._names if name.startswith(f"Lei {law}/")), "")
      articles = ("1",)
    if source not in self._names:
      return []
    url, name = self._names[source]
    found = []
    for number in articles:
      document = self._storage.load_text_by_origin_ref(f"{source}, art. {number}")
      if document:
        found.append(
          Hit(
            f"{url}, art. {number}",
            name,
            article_number(document.origin_ref, document.text),
            document.text,
          )
        )
    return found

  def hits(self, question: str) -> list[Hit]:
    """Domain articles first, then Planalto ones, each cited once."""
    direct = self._definitions(question)
    if direct:
      return direct
    return unique_hits([*self._domain(question), *search(self._db, question, PLANALTO_HITS)])


def load_extractor(data_dir: Path, db: Path) -> Extractor | None:
  """Quoted answers when the reranker is installed: domain statutes from the corpus (if any)
  by E5 meaning, the rest of Planalto from `db`."""
  if not has_index(db):
    return None
  reranker = load_reranker(data_dir)
  if reranker is None:
    return None
  path = corpus_db.path(data_dir)
  has_corpus = path.is_file()
  storage = CorpusStorage(data_dir) if has_corpus else None
  finder = ChatSearch(data_dir, db, storage, load_encoder(data_dir))
  return Extractor(finder, reranker)
