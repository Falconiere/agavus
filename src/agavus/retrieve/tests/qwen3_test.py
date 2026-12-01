"""The Qwen3 splitter keeps every character even after the encoder has run (needs the weights)."""

from pathlib import Path

import pytest

from agavus.config.settings import load_settings

qwen3 = pytest.importorskip("agavus.retrieve.qwen3")
CACHE = load_settings().data_dir / "models" / "qwen3"
needs_weights = pytest.mark.skipif(not CACHE.is_dir(), reason="Qwen3 weights not downloaded")


@needs_weights
def test_splitting_is_unchanged_by_encoding_and_loses_nothing() -> None:
  encoder = qwen3.Qwen3Encoder(Path(CACHE))
  text = " ".join(f"Art. {n}. O juiz poderá aplicar medida protetiva." for n in range(400))
  before = encoder.passage_parts(text)
  encoder.encode_passages(before[:2])  # truncation inside encoding must not leak into splitting
  after = encoder.passage_parts(text)
  assert before == after and "".join(after) == text
  assert len(after) > len(["first", "second"]) and all(len(p) < len(text) for p in after)
