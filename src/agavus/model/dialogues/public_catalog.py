"""Rebuild an out-of-area search hit from its indexed official Planalto capture for Qwen."""

import sqlite3
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from agavus.model.dialogues.evidence import Span, Statutes
from agavus.model.federal import FederalLaw, articles
from agavus.model.law_search import EMENTA, Hit
from agavus.model.planalto import PLANALTO_DIR, SITE
from agavus.model.sft_rules import law_card


class PublicSources(Statutes):
  def shown(self, span: Span) -> str:
    hit = self.articles[span.ref]
    if hit.number == EMENTA:
      return f"{self.excerpt(span)}\n\nFonte: {hit.name}."
    return super().shown(span)


@dataclass(frozen=True)
class Catalog:
  data: Path
  index: Path

  def _official(self, url: str, hit: Hit) -> Hit | None:
    if not url.startswith(SITE):
      return None
    relative = Path(url.removeprefix(SITE))
    if relative.is_absolute() or ".." in relative.parts:
      return None
    capture = self.data / PLANALTO_DIR / "sources" / f"{relative}.html"
    if not capture.is_file():
      return None
    payload = capture.read_bytes()
    card = law_card(url, payload)
    if hit.name != (card.name if card else url):
      return None
    if hit.number:
      body = dict(articles(FederalLaw(str(relative), str(relative)), payload)).get(hit.origin_ref)
    else:
      body = card.ementa if card else None
    if not body or body != " ".join(hit.text.split()):
      return None
    return Hit(hit.origin_ref, hit.name, hit.number, body)

  def sources(self, domain: Statutes, answers: Sequence[str]) -> Statutes:
    """Use the displayed citation only as a lookup key. Forward only reconstructed words."""
    found = domain.articles.copy()
    names = domain.citations.copy()
    with closing(sqlite3.connect(f"{self.index.resolve().as_uri()}?mode=ro", uri=True)) as db:
      for answer in answers:
        _, separator, citation = answer.rpartition("\n\nFonte: ")
        if not separator or citation in names or not citation.endswith("."):
          continue
        name, art, number = citation[:-1].rpartition(", art. ")
        if not art:
          name, number = citation[:-1], EMENTA
        candidates = db.execute(
          "SELECT url,origin_ref,name,number,text FROM articles WHERE name=? AND number=?",
          (name, number),
        )
        matches = [
          checked
          for url, ref, title, num, text in candidates
          if (checked := self._official(url, Hit(ref, title, num, text))) is not None
        ]
        if len(matches) == 1:
          hit = matches[0]
          names[citation] = hit.origin_ref
          found[hit.origin_ref] = hit
    return PublicSources(found, names)
