"""BM25 search over every Planalto article, so Agathe answers from retrieved law (§9).

The index is SQLite FTS5 with accents folded. Rows keep the verbatim `origin_ref` and the
law's citable name; answers and chat sources cite them as they are. Each law's ementa is a
row too, cited by the law's url with an empty article number. A query that names a law by
number ("Lei 8.078", "art. 49 da Lei nº 8.078") gets that law's article, or its ementa, first.
"""

import hashlib
import re
import sqlite3
import unicodedata
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from agavus.corpus.statutes import LAW_ALIASES, TOPICLESS_NAMES
from agavus.model.sft_rules import article_number, load_rule_sources
from agavus.store.live import (
  PLANALTO_SCHEMA,
  initialize_planalto,
  rebuild_planalto,
)
from agavus.store.live_paths import STORE_FILE, planalto_path
from agavus.store.registry import connect as connect_store

SEARCH_FILE = STORE_FILE
STOP_WORDS = frozenset(
  {"de", "da", "do", "o", "a", "que", "e", "em", "um", "uma", "para", "com", "por", "no", "na"}
  | {"os", "as", "dos", "das"}
  # In every law's name or article: no ranking signal, and each one scans the whole index.
  | {"lei", "art", "arts", "artigo", "nº", "nºs"}
)
# Shorter words are dropped from queries: single letters match nearly every article.
MIN_TERM = 2
# Dotted numbers stay whole, so "8.078" searches the phrase "8 078" and not every "078".
WORD = re.compile(r"\d+(?:\.\d+)+|\w+")
LAW_NAMED = re.compile(
  r"(?i)\b(lei\s+complementar|lei\s+delegada|decreto-lei|lei)\s+(?:n\s*[º°o.]*\s*)?"
  r"(\d{1,3}(?:\.\d{3})+|\d+)(?!\d)"
)
ARTICLE_NAMED = re.compile(r"(?i)\bart(?:igo|\.)?\s*(\d{1,3}(?:\.\d{3})+|\d+)\s*[º°o]?(-[a-z]+)?")
KIND_NAMES = {"lei complementar": "Lei Complementar", "lei delegada": "Lei Delegada"}
KIND_NAMES |= {"decreto-lei": "Decreto-Lei", "lei": "Lei"}
# Rows fetched per wanted hit within a named law, before other kinds sharing its number drop.
LAW_SLACK = 4
# An ementa row has no article number.
EMENTA = ""
SCHEMA = PLANALTO_SCHEMA


@dataclass(frozen=True)
class Hit:
  """One article found: its citation, the law's name, the article number and its text.

  An ementa hit has the number EMENTA and the law's url as its citation.
  """

  origin_ref: str
  name: str
  number: str
  text: str


def build_index(data_dir: Path) -> Path:
  """Replace only the Planalto component, preserving every other unified-store table."""
  cards, articles = load_rule_sources(data_dir)
  names = {card.url: card.name for card in cards}
  ementas = [(card.url, card.url, card.name, EMENTA, card.ementa) for card in cards if card.ementa]
  path = planalto_path(data_dir)
  with closing(connect_store(data_dir)):
    pass
  with closing(sqlite3.connect(path)) as connection:
    initialize(connection)
    with connection:
      connection.execute("DELETE FROM articles")
      connection.executemany(
        "INSERT INTO articles (origin_ref, url, name, number, text) VALUES (?, ?, ?, ?, ?)",
        (
          (origin_ref, url, names.get(url, url), article_number(origin_ref, text), text)
          for url, found in sorted(articles.items())
          for origin_ref, text in found
        ),
      )
      connection.executemany(
        "INSERT INTO articles (origin_ref, url, name, number, text) VALUES (?, ?, ?, ?, ?)",
        ementas,
      )
      rebuild(connection, commit=False)
  return path


def initialize(connection: sqlite3.Connection) -> None:
  """Apply the Planalto component schema to an open SQLite database."""
  initialize_planalto(connection)


def rebuild(connection: sqlite3.Connection, *, commit: bool = True) -> None:
  """Rebuild the external-content FTS index from canonical article rows."""
  rebuild_planalto(connection, commit=commit)


def snapshot_index(source: Path, target: Path) -> Path:
  """Write a Planalto-only evaluation snapshot without private unified tables."""
  target.parent.mkdir(parents=True, exist_ok=True)
  with TemporaryDirectory(dir=target.parent) as staging:
    temporary = Path(staging) / target.name
    with closing(sqlite3.connect(temporary, uri=True)) as connection:
      initialize(connection)
      uri = f"{source.resolve().as_uri()}?mode=ro"
      connection.execute("ATTACH DATABASE ? AS live", (uri,))
      with connection:
        connection.execute("INSERT INTO articles SELECT * FROM live.articles")
        rebuild(connection, commit=False)
      connection.execute("DETACH DATABASE live")
    temporary.replace(target)
  return target


def index_fingerprint(db: Path) -> str:
  """Stable digest of Planalto rows only, independent of other unified-store writes."""
  digest = hashlib.sha256()
  with closing(_connect(db)) as connection:
    for row in connection.execute(
      "SELECT id,origin_ref,url,name,number,text FROM articles ORDER BY id"
    ):
      digest.update(_json_row(row))
  return digest.hexdigest()


def _json_row(row: Sequence[object]) -> bytes:
  """Length-delimited SQLite row bytes for a stable local fingerprint."""
  return b"".join(
    str(len(raw)).encode() + b":" + raw
    for raw in (str(value).encode("utf-8") if value is not None else b"" for value in row)
  )


def _connect(db: Path) -> sqlite3.Connection:
  """Read-only, so a missing index raises instead of becoming an empty file."""
  return sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)


def has_index(db: Path) -> bool:
  """Whether a database contains the Planalto article and FTS components."""
  if not db.is_file():
    return False
  with closing(_connect(db)) as connection:
    names = {
      str(row[0])
      for row in connection.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name IN ('articles','search')"
      )
    }
  return names == {"articles", "search"}


def index_counts(db: Path) -> tuple[int, int]:
  """(articles, laws) in the index; ementa rows are not articles."""
  with closing(_connect(db)) as connection:
    articles, laws = connection.execute(
      "SELECT coalesce(sum(number != ?), 0), count(DISTINCT url) FROM articles", (EMENTA,)
    ).fetchone()
  return int(articles), int(laws)


def match_terms(query: str) -> str:
  """The query as an OR of quoted words, stop words and single letters dropped."""
  words = dict.fromkeys(word.casefold() for word in WORD.findall(query))
  kept = [word for word in words if len(word) >= MIN_TERM and word not in STOP_WORDS]
  return " OR ".join(f'"{word}"' for word in kept)


def _thousands(number: str) -> str:
  """'8078' and '8.078' both as '8.078', the way law names and articles write them."""
  return f"{int(number.replace('.', '')):,}".replace(",", ".")


@dataclass(frozen=True)
class NamedLaw:
  """A law the query names: how its name starts ('Lei nº 8.078,') and its number."""

  prefix: str
  number: str


def _folded(text: str) -> str:
  """Casefolded without accents, so 'Codigo Civil' matches 'código civil'."""
  decomposed = unicodedata.normalize("NFKD", text.casefold())
  return "".join(char for char in decomposed if not unicodedata.combining(char))


def _popular(alias: str) -> NamedLaw:
  """The NamedLaw for a popular name, from its alias ('Lei 11.340/2006')."""
  number = LAW_ALIASES[alias].removeprefix("Lei ").partition("/")[0]
  return NamedLaw(f"Lei nº {number},", number)


def named_law(query: str) -> NamedLaw | None:
  """The law the query names by kind and number ('Lei 8078', 'Decreto-Lei nº 6.887') or by a
  popular name that says which law ('Lei Maria da Penha', 'Código Civil'), if any."""
  found = LAW_NAMED.search(query)
  if found is None:
    folded = _folded(query)
    named = [alias for alias in TOPICLESS_NAMES if _folded(alias).removeprefix("lei ") in folded]
    return _popular(named[0]) if named else None
  kind = KIND_NAMES[" ".join(found.group(1).casefold().split())]
  number = _thousands(found.group(2))
  return NamedLaw(f"{kind} nº {number},", number)


def named_articles(query: str) -> list[str]:
  """Numbers the query's 'art. N' may be written as in the index ('1º', '49', '12-C')."""
  found = ARTICLE_NAMED.search(query)
  if found is None:
    return []
  number, suffix = _thousands(found.group(1)), (found.group(2) or "").upper()
  return [number + suffix, number + "º" + suffix]


def _pinned(connection: sqlite3.Connection, law: NamedLaw, numbers: list[str]) -> list[Hit]:
  """The named law's asked article, or its ementa when no article is asked."""
  wanted = numbers or [EMENTA]
  marks = ", ".join("?" * len(wanted))
  rows = connection.execute(
    "SELECT origin_ref, name, number, text FROM articles "
    f"WHERE name GLOB ? AND number IN ({marks}) ORDER BY id LIMIT 1",
    (law.prefix + "*", *wanted),
  ).fetchall()
  return [Hit(*row) for row in rows]


def _ranked(
  connection: sqlite3.Connection, expression: str, law: NamedLaw | None, k: int
) -> list[Hit]:
  """BM25 hits, only within `law` when given.

  The law's number as a phrase in the name column keeps the match an index intersection;
  the name prefix then drops other kinds with the same number.
  """
  if law is not None:
    expression = f'({expression}) AND name : "{law.number}"'
  rows = connection.execute(
    "SELECT origin_ref, name, number, text FROM search WHERE search MATCH ? ORDER BY rank LIMIT ?",
    (expression, k if law is None else k * LAW_SLACK),
  ).fetchall()
  hits = [Hit(*row) for row in rows]
  return hits if law is None else [hit for hit in hits if hit.name.startswith(law.prefix)][:k]


def unique_hits(hits: Sequence[Hit]) -> list[Hit]:
  """`hits` in order, each citation once."""
  unique: dict[str, Hit] = {}
  for hit in hits:
    unique.setdefault(hit.origin_ref, hit)
  return list(unique.values())


def search(db: Path, query: str, k: int = 3) -> list[Hit]:
  """The `k` best articles for `query`; a law named by number comes first, then BM25."""
  expression, law = match_terms(query), named_law(query)
  if k < 1 or not (expression or law):
    return []
  with closing(_connect(db)) as connection:
    found = [] if law is None else _pinned(connection, law, named_articles(query))
    if expression and law is not None:
      found += _ranked(connection, expression, law, k)
    if expression:
      found += _ranked(connection, expression, None, k)
  return unique_hits(found)[:k]


def article(db: Path, origin_ref: str) -> Hit | None:
  """The indexed article cited as `origin_ref`, if any."""
  with closing(_connect(db)) as connection:
    row = connection.execute(
      "SELECT origin_ref, name, number, text FROM articles WHERE origin_ref = ? ORDER BY id",
      (origin_ref,),
    ).fetchone()
  return None if row is None else Hit(*row)


def law_names(db: Path) -> dict[str, str]:
  """Each indexed law's url and citable name."""
  with closing(_connect(db)) as connection:
    return dict(connection.execute("SELECT url, name FROM articles GROUP BY url").fetchall())


def labeled(db: Path, name: str, number: str) -> Hit | None:
  """The indexed row a context label names: law name and article number (EMENTA for ementa)."""
  with closing(_connect(db)) as connection:
    row = connection.execute(
      "SELECT origin_ref, name, number, text FROM articles WHERE name = ? AND number = ? "
      "ORDER BY id LIMIT 1",
      (name, number),
    ).fetchone()
  return None if row is None else Hit(*row)
