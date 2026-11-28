"""Freeze the CPU chat's public article indexes before the reserved run."""

import shutil
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from agavus.corpus import db
from agavus.corpus.records import TextSource
from agavus.corpus.storage import CorpusStorage
from agavus.model.chat_search import ChatSearch
from agavus.model.dialogues.journal import Journal, encoded
from agavus.model.dialogues.manifest import embedding_hash, file_hash
from agavus.model.law_search import SEARCH_FILE
from agavus.model.passages import Extractor
from agavus.model.reranker import load_reranker
from agavus.retrieve.encoder import MODEL_VERSION, load_encoder


def _indexes(data: Path, folder: Path) -> str:
  documents = CorpusStorage(data).load_texts_by_source(TextSource.STATUTE)
  ids = {doc.id for doc in documents}
  if not ids:
    raise ValueError("no domain statutes")
  with TemporaryDirectory(dir=folder) as staging:
    temporary = Path(staging)
    copy = CorpusStorage(temporary)
    copy.save_texts(documents)
    source = (data / "processed" / db.DB_NAME).resolve().as_uri()
    with (
      closing(sqlite3.connect(f"{source}?mode=ro", uri=True)) as conn,
      closing(db.connect(temporary)) as dest,
      dest,
    ):
      rows = conn.execute(
        "SELECT doc_id,model_version,dim,vector FROM embeddings WHERE model_version=?",
        (MODEL_VERSION,),
      )
      dest.executemany(
        "INSERT INTO embeddings VALUES (?,?,?,?)",
        (row for row in rows if row[0].partition("#")[0] in ids),
      )
    if embedding_hash(temporary) != embedding_hash(data):
      raise ValueError("domain vector snapshot differs")
    # This Planalto index is immutable between whole-file replacements by build-search.
    catalog = temporary / "planalto.db"
    shutil.copyfile(data / SEARCH_FILE, catalog)
    expected = file_hash(data / SEARCH_FILE)
    if file_hash(catalog) != expected:
      raise ValueError("Planalto search index changed during freeze")
    (folder / "processed").mkdir(exist_ok=True)
    (copy.processed / db.DB_NAME).replace(folder / "processed" / db.DB_NAME)
    catalog.replace(folder / "planalto.db")
  return encoded({"planalto": expected, "domain": file_hash(folder / "processed" / db.DB_NAME)})


def frozen_extractor(data: Path, folder: Path) -> Extractor:
  journal = Journal(folder)
  hashes = journal.cached("indexes", lambda: _indexes(data, folder))
  domain = folder / "processed" / db.DB_NAME
  catalog = folder / "planalto.db"
  if hashes != encoded({"domain": file_hash(domain), "planalto": file_hash(catalog)}):
    raise ValueError("frozen search index changed")
  reranker, encoder = load_reranker(data), load_encoder(data)
  if not reranker or not encoder:
    raise ValueError("CPU search requires the pinned encoder and reranker")
  return Extractor(ChatSearch(data, catalog, CorpusStorage(folder), encoder), reranker)
