"""Qwen3-Embedding-0.6B: the stronger local multilingual encoder for the research index.

Pinned by revision, run locally (MPS on a Mac, CUDA on a rented GPU, CPU otherwise; a GPU only
makes it faster). Queries carry the model's instruction prefix, passages are embedded as they
are, vectors are last-token pooled and normalized. Needs torch and transformers (the `learned`
or `dev` extras), so it is imported only when selected.
"""

from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoModel, AutoTokenizer

from agavus.retrieve.encoder import FloatArray

REPO = "Qwen/Qwen3-Embedding-0.6B"
REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
VERSION = f"qwen3-embedding-0.6b@{REVISION[:8]}"
DIMENSION = 1024
MAX_TOKENS = 512  # fragment size: citable excerpts, not whole decisions
BATCH = 16
TASK = (
  "Instruct: Dada uma pergunta jurídica em português, recupere trechos de lei, decisões ou "
  "doutrina que a respondam\nQuery: "
)


def device() -> str:
  """The fastest local device available."""
  if torch.cuda.is_available():
    return "cuda"
  return "mps" if torch.backends.mps.is_available() else "cpu"


class Qwen3Encoder:
  """Qwen3 embedding with instruction-prefixed queries and last-token pooling."""

  version = VERSION
  dimension = DIMENSION

  def __init__(self, cache: Path | None = None) -> None:
    self._device = device()
    self._tokenizer = AutoTokenizer.from_pretrained(
      REPO, revision=REVISION, padding_side="left", cache_dir=cache
    )
    dtype = torch.float32 if self._device == "cpu" else torch.float16
    model = AutoModel.from_pretrained(REPO, revision=REVISION, dtype=dtype, cache_dir=cache)
    self._model = model.to(self._device).eval()
    # Its own tokenizer: encoding with truncation=True switches truncation on in the shared one,
    # which would cut every later passage after ~576 tokens and lose the rest of the text.
    self._splitter = Tokenizer.from_str(self._tokenizer.backend_tokenizer.to_str())
    self._splitter.no_truncation()
    self._batch_size = BATCH * 4 if self._device == "cuda" else BATCH

  def passage_parts(self, text: str) -> list[str]:
    """Fragments of at most MAX_TOKENS tokens, keeping every character: the text is tokenized
    once and cut at token offsets (linear, unlike re-tokenizing the rest for each fragment)."""
    offsets = self._splitter.encode(text, add_special_tokens=False).offsets
    cuts = [offsets[i][0] for i in range(MAX_TOKENS, len(offsets), MAX_TOKENS)]
    bounds = [0, *[cut for cut in cuts if 0 < cut < len(text)], len(text)]
    return [text[start:end] for start, end in pairwise(bounds) if end > start]

  def encode_queries(self, texts: Sequence[str]) -> FloatArray:
    """One unit vector per question, with the retrieval instruction."""
    return self._encode([TASK + text for text in texts])

  def encode_passages(self, texts: Sequence[str]) -> FloatArray:
    """One unit vector per passage."""
    return self._encode(list(texts))

  def _encode(self, texts: list[str]) -> FloatArray:
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths per batch
    vectors = np.zeros((len(texts), DIMENSION))
    for start in range(0, len(order), self._batch_size):
      chosen = order[start : start + self._batch_size]
      vectors[chosen] = self._batch([texts[i] for i in chosen])
    return vectors

  def _batch(self, texts: list[str]) -> FloatArray:
    batch = self._tokenizer(
      texts, padding=True, truncation=True, max_length=MAX_TOKENS + 64, return_tensors="pt"
    ).to(self._device)
    with torch.no_grad():
      hidden = self._model(**batch).last_hidden_state[:, -1]  # left padding: last = final token
    pooled = torch.nn.functional.normalize(hidden.float(), dim=-1)
    return np.asarray(pooled.cpu().numpy(), dtype=np.float64)
