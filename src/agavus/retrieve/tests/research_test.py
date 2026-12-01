"""Regression coverage for attributed research passages (synthetic only)."""

import sqlite3
from collections.abc import Sequence

import numpy as np
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from agavus.retrieve.encoder import FloatArray, OnnxEncoder, split_passage
from agavus.retrieve.research import Passage, Scope, document, nearest, prepare, put, tag

MAX_TOKENS = 8


class AxisEncoder:
  """Small deterministic semantic encoder for an in-memory store."""

  def encode_queries(self, texts: Sequence[str]) -> FloatArray:
    return np.array([[1.0, 0.0] for _ in texts])

  def encode_passages(self, texts: Sequence[str]) -> FloatArray:
    return np.array([[1.0, 0.0] if "medida" in text else [0.0, 1.0] for text in texts])


class FragmentEncoder(AxisEncoder, OnnxEncoder):
  """Tokenizer-backed fragmenter without model weights or an ONNX session."""

  def __init__(self) -> None:
    self._tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "passage": 1}, unk_token="[UNK]"))
    self._tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    self._tokenizer.enable_truncation(max_length=MAX_TOKENS)


def test_attributed_sources_deduplicate_reruns_and_default_to_citable_kinds() -> None:
  db = sqlite3.connect(":memory:")
  encoder = AxisEncoder()
  prepare(db)
  passages = (
    Passage("statute", "Lei 11.340/2006, art. 22", "medida protetiva", "Planalto"),
    Passage("publication", "TJDFT-public", "medida protetiva", "TJDFT"),
    Passage("asr-review", "private", "medida protetiva", "private"),
    Passage("validation", "held-out", "medida protetiva", "private"),
    Passage("example", "seed", "medida protetiva", "synthetic"),
  )
  put(db, encoder, passages)
  put(db, encoder, passages)
  found = nearest(db, encoder, "qual medida?", Scope(limit=3))
  assert {(item.origin, item.credit) for item in found} == {
    ("Lei 11.340/2006, art. 22", "Planalto"),
    ("TJDFT-public", "TJDFT"),
  }
  assert nearest(db, encoder, "qual medida?", Scope(kinds=("asr-review",))) == [passages[2]]


def test_split_passage_preserves_characters_with_the_encoder_prefix() -> None:
  tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "passage": 1}, unk_token="[UNK]"))
  tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
  tokenizer.enable_truncation(max_length=MAX_TOKENS)
  text = " um dois três quatro cinco seis sete oito nove dez"
  parts = split_passage(tokenizer, text)
  assert len(parts) > 1
  assert "".join(parts) == text
  assert all(not tokenizer.encode("passage: " + part).overflowing for part in parts)
  assert split_passage(tokenizer, " curto") == [" curto"]


def test_existing_source_cannot_change_its_fragment_count() -> None:
  db = sqlite3.connect(":memory:")
  encoder = FragmentEncoder()
  prepare(db)
  original = Passage("statute", "Lei 1, art. 1", "curto", "Planalto")
  put(db, encoder, (original,))
  with pytest.raises(ValueError):
    put(db, encoder, (Passage("statute", original.origin, " palavra" * 20, "Planalto"),))
  assert nearest(db, encoder, "consulta", Scope(kinds=("statute",))) == [original]


def test_labels_select_whole_documents_and_never_widen_the_kinds() -> None:
  db = sqlite3.connect(":memory:")
  encoder = AxisEncoder()
  prepare(db)
  pages = (
    Passage("reference", "extra:a.pdf#p1", "medida protetiva página um", "A"),
    Passage("reference", "extra:a.pdf#p2", "medida protetiva página dois", "A"),
    Passage("reference", "extra:b.pdf#p1", "medida protetiva outra obra", "B"),
    Passage("statute", "Lei 11.340/2006, art. 22", "medida protetiva", "Planalto"),
  )
  put(db, encoder, pages)
  tag(db, "reference", [document("extra:a.pdf#p1")], ["Assunto:Guarda", " "])
  scope = Scope(kinds=("reference",), limit=5, label="assunto:guarda")
  assert {p.origin for p in nearest(db, encoder, "medida?", scope)} == {
    "extra:a.pdf#p1",
    "extra:a.pdf#p2",
  }
  assert nearest(db, encoder, "medida?", Scope(kinds=("statute",), label="assunto:guarda")) == []
  labels = db.execute("SELECT label FROM rag_labels").fetchall()
  assert labels == [("assunto:guarda",)]
