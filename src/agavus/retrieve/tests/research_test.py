"""Regression coverage for attributed research passages (synthetic only)."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from agavus.retrieve.encoder import MODEL_VERSION, FloatArray, OnnxEncoder, split_passage
from agavus.retrieve.research import (
  DIMENSION,
  Passage,
  Scope,
  build_text_index,
  document,
  nearest,
  open_table,
  put,
  tag,
)

MAX_TOKENS = 8


class AxisEncoder:
  """Small deterministic semantic encoder for an in-memory store."""

  version = MODEL_VERSION
  dimension = DIMENSION

  def passage_parts(self, text: str) -> list[str]:
    return [text]

  def encode_queries(self, texts: Sequence[str]) -> FloatArray:
    return np.array([axis(0) for _ in texts])

  def encode_passages(self, texts: Sequence[str]) -> FloatArray:
    return np.array([axis(0) if "medida" in text else axis(1) for text in texts])


def axis(index: int) -> FloatArray:
  """A unit vector of the stored dimension."""
  vector = np.zeros(DIMENSION)
  vector[index] = 1.0
  return vector


class FragmentEncoder(AxisEncoder, OnnxEncoder):
  """Tokenizer-backed fragmenter without model weights or an ONNX session."""

  def __init__(self) -> None:
    self._tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "passage": 1}, unk_token="[UNK]"))
    self._tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    self._tokenizer.enable_truncation(max_length=MAX_TOKENS)


def test_attributed_sources_deduplicate_reruns_and_default_to_citable_kinds(tmp_path: Path) -> None:
  db = open_table(tmp_path)
  encoder = AxisEncoder()
  passages = (
    Passage("statute", "Lei 11.340/2006, art. 22", "medida protetiva", "Planalto"),
    Passage("publication", "TJDFT-public", "medida protetiva", "TJDFT"),
    Passage("asr-review", "private", "medida protetiva", "private"),
    Passage("validation", "held-out", "medida protetiva", "private"),
    Passage("example", "seed", "medida protetiva", "synthetic"),
  )
  put(db, encoder, passages)
  assert put(db, encoder, passages) == 0  # a rerun adds nothing
  assert db.count_rows() == len(passages)
  build_text_index(db)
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


def test_existing_source_cannot_change_its_fragment_count(tmp_path: Path) -> None:
  db = open_table(tmp_path)
  encoder = FragmentEncoder()
  original = Passage("statute", "Lei 1, art. 1", "curto", "Planalto")
  put(db, encoder, (original,))
  with pytest.raises(ValueError):
    put(db, encoder, (Passage("statute", original.origin, " palavra" * 20, "Planalto"),))
  assert nearest(db, encoder, "consulta", Scope(kinds=("statute",))) == [original]


def test_labels_select_whole_documents_and_never_widen_the_kinds(tmp_path: Path) -> None:
  db = open_table(tmp_path)
  encoder = AxisEncoder()
  pages = (
    Passage("reference", "extra:a.pdf#p1", "medida protetiva página um", "A"),
    Passage("reference", "extra:a.pdf#p2", "medida protetiva página dois", "A"),
    Passage("reference", "extra:b.pdf#p1", "medida protetiva outra obra", "B"),
    Passage("statute", "Lei 11.340/2006, art. 22", "medida protetiva", "Planalto"),
  )
  put(db, encoder, pages)
  tag(db, "reference", [document("extra:a.pdf#p1")], ["Assunto:Guarda", " "])
  build_text_index(db)
  scope = Scope(kinds=("reference",), limit=5, label="assunto:guarda")
  assert {p.origin for p in nearest(db, encoder, "medida?", scope)} == {
    "extra:a.pdf#p1",
    "extra:a.pdf#p2",
  }
  assert nearest(db, encoder, "medida?", Scope(kinds=("statute",), label="assunto:guarda")) == []
  rows = db.search().where("document = 'extra:a.pdf'").select(["labels"]).to_list()
  assert [row["labels"] for row in rows] == [["assunto:guarda"], ["assunto:guarda"]]


def test_full_statute_store_joins_only_when_curated_statutes_are_far(tmp_path: Path) -> None:
  db = open_table(tmp_path)
  encoder = AxisEncoder()
  far = Passage("statute", "Lei 1/2000, art. 1", "outro assunto", "curado")
  full = Passage("statute", "Lei nº 2, art. 2", "medida", "Planalto", ("fonte:planalto",))
  put(db, encoder, (far, full))
  assert nearest(db, encoder, "medida?", Scope(kinds=("statute",), limit=1)) == [full]
  near = Passage("statute", "Lei 1/2000, art. 3", "medida protetiva", "curado")
  put(db, encoder, (near,))
  assert nearest(db, encoder, "medida?", Scope(kinds=("statute",), limit=2)) == [near, far]
