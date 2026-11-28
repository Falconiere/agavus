"""Resolve a displayed quotation against an independent public statute snapshot."""

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from agavus.corpus.db import DB_NAME
from agavus.corpus.statutes import STATUTES, decode_html, parse_statute
from agavus.model.chat_search import statute_names
from agavus.model.dialogues.scenarios import Turn
from agavus.model.law_search import Hit
from agavus.model.planalto import PLANALTO_DIR, SITE
from agavus.model.sft_context import NOT_FOUND
from agavus.model.sft_rules import article_number


@dataclass(frozen=True)
class Span:
  """Coordinates in one frozen, whitespace-normalized official article."""

  ref: str
  start: int
  end: int


@dataclass(frozen=True)
class Statutes:
  """Allowlisted public articles indexed by both origin and the citation shown in chat."""

  articles: dict[str, Hit]
  citations: dict[str, str]

  def excerpt(self, span: Span) -> str:
    hit = self.articles[span.ref]
    if not 0 <= span.start < span.end <= len(hit.text):
      raise ValueError("span outside statute")
    return hit.text[span.start : span.end]

  def shown(self, span: Span) -> str:
    hit = self.articles[span.ref]
    return f"{self.excerpt(span)}\n\nFonte: {hit.name}, art. {hit.number}."

  def identify(self, answer: str) -> Span | None:
    body, separator, citation = answer.rpartition("\n\nFonte: ")
    ref = self.citations.get(citation)
    body = body.removesuffix(" …")
    if not separator or not ref or not body:
      return None
    start = self.articles[ref].text.find(body)
    return None if start < 0 else Span(ref, start, start + len(body))

  def exemplar(self, turn: Turn) -> str:
    if turn.action == "abster":
      return NOT_FOUND
    if not turn.ref:
      return turn.example
    text = self.articles[turn.ref].text
    offset = text.casefold().index(turn.anchor.casefold())
    # Keep the legal premise around the anchor. Paragraphs about other matters are distractors.
    start = max(0, text.rfind(" § ", 0, offset) + 1)
    end = text.find(" § ", offset + len(turn.anchor))
    body = text[start : end if end != -1 else len(text)]
    if turn.ref.endswith(", art. 22"):
      body = body.partition(" III -")[0]
    return self.shown(Span(turn.ref, start, start + len(body)))


def load_statutes(data_dir: Path) -> Statutes:
  """Load only registered statute rows. Source and allowed law are checked independently."""
  names = statute_names(data_dir)
  db = (data_dir / "processed" / DB_NAME).resolve()
  articles = {}
  citations = {}
  with closing(sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True)) as conn:
    refs = {row[0] for row in conn.execute("SELECT origin_ref FROM texts WHERE source='statute'")}
  for law in STATUTES:
    url, name = names[law.name]
    path = data_dir / PLANALTO_DIR / "sources" / f"{url.removeprefix(SITE)}.html"
    documents = parse_statute(law.name, decode_html(path.read_bytes()), url, law.article_range)
    for doc in documents:
      ref = doc.origin_ref
      if ref not in refs:
        continue
      number = ref.partition(", art. ")[2]
      hit = Hit(
        f"{url}, art. {number}", name, article_number(ref, doc.text), " ".join(doc.text.split())
      )
      articles[ref] = hit
      citations[f"{name}, art. {hit.number}."] = ref
  return Statutes(articles, citations)


def objective(turn: Turn, shown: str, span: Span | None) -> bool:
  """Objective constraints apply to the actual text shown; semantic support is judged apart."""
  answer = shown.strip().casefold()
  if turn.action == "citar":
    return span is not None and span.ref == turn.ref
  if turn.action == "abster":
    return shown == NOT_FOUND
  if turn.action == "esclarecer":
    return bool(answer) and span is None and "?" in answer and "fonte:" not in answer
  words = answer.split()
  return (
    bool(words)
    and shown != NOT_FOUND
    and turn.require.casefold() in answer
    and (not turn.forbid or turn.forbid.casefold() not in answer)
    and (not turn.max_words or len(words) <= turn.max_words)
  )
