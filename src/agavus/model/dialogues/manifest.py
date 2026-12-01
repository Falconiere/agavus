"""Pin data, judges, CPU models and search settings before any reserved question is asked."""

import hashlib
import sqlite3
from collections.abc import Sequence
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

import httpx

from agavus.corpus import db as corpus_db
from agavus.model import reranker
from agavus.model.chat_search import DOMAIN_HITS, PLANALTO_HITS
from agavus.model.dialogues.evidence import Statutes
from agavus.model.dialogues.journal import Journal, fingerprint
from agavus.model.dialogues.pilot import calibration, examiner_id, local_version
from agavus.model.dialogues.review import INKLING, OLLAMA, QWEN
from agavus.model.dialogues.scenarios import Scenario
from agavus.model.law_search import SEARCH_FILE, index_fingerprint
from agavus.model.passages import MIN_SCORE
from agavus.model.tokenizer import TOKENIZER_FILE
from agavus.retrieve import encoder


def file_hash(path: Path) -> str:
  with path.open("rb") as stream:
    return hashlib.file_digest(stream, "sha256").hexdigest()


def suite(cases: Sequence[Scenario], laws: Statutes) -> dict[str, object]:
  families: dict[str, str] = {}
  ids = set()
  for c in cases:
    if c.id in ids or families.setdefault(c.family, c.split) != c.split:
      raise ValueError("duplicate scenario or family across splits")
    ids.add(c.id)
    for t in c.turns:
      if t.ref:
        laws.exemplar(t)
  return {
    "cases": [asdict(c) | {"id": c.id} for c in cases],
    "statutes": fingerprint({k: asdict(v) for k, v in laws.articles.items()}),
  }


def judge_versions() -> dict[str, str]:
  with httpx.Client(trust_env=False, timeout=10) as client:
    response = client.get(OLLAMA + "/api/tags")
    response.raise_for_status()
    matches = [
      row["digest"] for row in response.json()["models"] if row["name"] == f"{INKLING}:latest"
    ]
  if len(matches) != 1:
    raise ValueError("Inkling model not installed")
  return {"inkling": matches[0], "qwen": QWEN, "rubric": examiner_id()}


def embedding_hash(data: Path) -> str:
  digest = hashlib.sha256()
  db = corpus_db.path(data)
  with closing(sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)) as conn:
    for doc_id, dim, vector in conn.execute(
      "SELECT doc_id,dim,vector FROM embeddings WHERE model_version=? ORDER BY doc_id",
      (encoder.MODEL_VERSION,),
    ):
      digest.update(f"{doc_id}/{dim}/".encode())
      digest.update(vector)
  return digest.hexdigest()


def configuration(data: Path, run: Path, legal: str) -> dict[str, object]:
  files = [
    run / "run.json",
    run / "model.pt",
    data / TOKENIZER_FILE,
    encoder.encoder_dir(data) / encoder.MODEL_FILE,
    encoder.encoder_dir(data) / encoder.TOKENIZER_FILE,
    reranker.reranker_dir(data) / reranker.MODEL_FILE,
    reranker.reranker_dir(data) / reranker.TOKENIZER_FILE,
  ]
  code = Path(__file__).resolve().parents[2]
  return {
    "checkpoint": run.name,
    "local_judgment": local_version(examiner_id()),
    "embeddings": embedding_hash(data),
    "planalto_index": index_fingerprint(data / SEARCH_FILE),
    "weights_and_search": [file_hash(p) for p in files],
    "generation_code": fingerprint(
      [
        file_hash(code / name)
        for name in (
          "model/dialogues/candidate.py",
          "model/passages.py",
          "model/chat_search.py",
          "model/agathe.py",
          "model/generation.py",
          "model/law_search.py",
          "server/api.py",
          "retrieve/dense.py",
        )
      ]
    ),
    "evaluation_code": fingerprint(
      {
        str(p.relative_to(code)): file_hash(p)
        for domain in ("model", "server", "retrieve")
        for p in (code / domain).rglob("*.py")
        if "tests" not in p.parts
      }
    ),
    "judges": judge_versions(),
    "domain_hits": DOMAIN_HITS,
    "planalto_hits": PLANALTO_HITS,
    "min_score": MIN_SCORE,
    "legal": legal,
  }


def authorize_exam(cases: Sequence[Scenario], folder: Path, version: str) -> None:
  for name in ("inkling", "qwen"):
    stats = calibration(cases, folder, name, version)
    if stats["pending"] or stats["critical_errors"]:
      raise ValueError(f"reserved exam locked: {name} {stats}")


def freeze_run(folder: Path, split: str, setup: dict[str, object], data_id: str) -> Journal:
  journal = Journal(folder)
  journal.freeze("manifest", {"split": split, "configuration": setup, "suite_sha256": data_id})
  return journal
