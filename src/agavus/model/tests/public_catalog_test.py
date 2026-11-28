"""Public selections are reconstructed from the official capture, including non-gold laws."""

import sqlite3
from contextlib import closing
from pathlib import Path

from agavus.model.dialogues.evidence import Statutes
from agavus.model.dialogues.public_catalog import Catalog
from agavus.model.law_search import SCHEMA
from agavus.model.planalto import PLANALTO_DIR, SITE


def test_catalog_uses_only_matching_official_words(tmp_path: Path) -> None:
  index = tmp_path / "search.db"
  relative = "leis/simulada.htm"
  url = SITE + relative
  body = "Art. 1º O mapa é azul."
  html = f"<html><p>{body}</p></html>".encode()
  capture = tmp_path / PLANALTO_DIR / "sources" / (relative + ".html")
  capture.parent.mkdir(parents=True)
  capture.write_bytes(html)
  ref = url + ", art. 1"
  with closing(sqlite3.connect(index)) as db, db:
    db.executescript(SCHEMA)
    db.execute(
      "INSERT INTO articles (origin_ref,url,name,number,text) VALUES (?,?,?,?,?)",
      (ref, url, url, "1º", body),
    )
  shown = f"{body}\n\nFonte: {url}, art. 1º."
  laws = Statutes({}, {})
  catalog = Catalog(tmp_path, index)
  public = catalog.sources(laws, [shown])
  span = public.identify(shown)
  assert span and public.shown(span) == shown
  assert public.identify(shown.replace("azul", "texto privado")) is None
  capture.write_bytes(html.replace(b"azul", b"verde"))
  assert catalog.sources(laws, [shown]).identify(shown) is None
