"""Tests for the isolated, bounded-memory long-context experiment."""

import pytest
import torch

from agavus.model.agathe import AgatheConfig, start
from agavus.model.long_context import (
  ExperimentConfig,
  SparseCache,
  extend_native,
  native_input,
  run_native,
)
from agavus.model.tokenizer import train_tokenizer

TOKENIZER = train_tokenizer(["começo meio fim"] * 8, 300)
MODEL = start(
  TOKENIZER,
  AgatheConfig(context=8, width=16, heads=2, kv_heads=1, layers=2, inner_width=64),
)
MARKED_LENGTH = 128
STREAM_LENGTH = 257
BLOCK_SIZE = 32
MEMORY_TOKENS = 16


def test_native_input_places_markers_at_beginning_middle_and_end() -> None:
  """Catch an experiment that claims three probes but never supplies their native tokens."""
  source = native_input(TOKENIZER, MARKED_LENGTH)

  assert source.length == MARKED_LENGTH
  assert [probe.name for probe in source.probes] == ["beginning", "middle", "end"]
  assert [probe.position for probe in source.probes] == [0, MARKED_LENGTH // 2, MARKED_LENGTH - 1]
  assert len({probe.token_id for probe in source.probes}) == len(source.probes)
  markers = source.block(0, MARKED_LENGTH, "cpu")
  for probe in source.probes:
    assert markers[0, probe.position].item() == probe.token_id


def test_streams_global_positions_with_bounded_attention_and_probe_logits() -> None:
  """Catch a dense whole-input path or a full sequence-by-vocabulary result."""
  source = native_input(TOKENIZER, STREAM_LENGTH)
  result = run_native(
    MODEL, source, ExperimentConfig(block_size=BLOCK_SIZE, memory_tokens=MEMORY_TOKENS)
  )

  assert result.accepted
  assert not result.quality_demonstrated
  assert result.processed_tokens == STREAM_LENGTH
  assert result.max_attention_tokens <= BLOCK_SIZE + MEMORY_TOKENS
  assert result.peak_cache_tokens <= MEMORY_TOKENS * len(MODEL.layers)
  assert [probe.position for probe in result.probes] == [0, STREAM_LENGTH // 2, STREAM_LENGTH - 1]
  assert all(probe.predicted_token for probe in result.probes)
  assert torch.isfinite(torch.tensor([probe.score for probe in result.probes])).all()
  assert [row.name for row in result.recall] == ["beginning", "middle", "end"]
  assert all(row.expected_token.strip() for row in result.recall)
  assert torch.isfinite(torch.tensor([row.expected_score for row in result.recall])).all()


def test_sparse_kv_cache_survives_successive_logical_conversation_calls() -> None:
  """Catch a continuation path that silently discards the prior block's K/V anchors."""
  source = native_input(TOKENIZER, 2 * BLOCK_SIZE)
  options = ExperimentConfig(block_size=BLOCK_SIZE, memory_tokens=MEMORY_TOKENS)
  cache = SparseCache.empty(MODEL)

  extend_native(MODEL, source.block(0, BLOCK_SIZE, "cpu"), cache, options)
  extend_native(MODEL, source.block(BLOCK_SIZE, BLOCK_SIZE, "cpu"), cache, options)

  assert cache.next_offset == 2 * BLOCK_SIZE
  assert all(memory is not None and memory.count() <= MEMORY_TOKENS for memory in cache.memories)
  assert all(int(memory.positions[0]) == 0 for memory in cache.memories if memory is not None)


def test_extension_rejects_an_unbounded_user_chunk() -> None:
  """Catch a public continuation call that could allocate a dense oversized attention matrix."""
  source = native_input(TOKENIZER, BLOCK_SIZE + 1)
  cache = SparseCache.empty(MODEL)

  with pytest.raises(ValueError, match="exceed block_size"):
    extend_native(
      MODEL,
      source.block(0, BLOCK_SIZE + 1, "cpu"),
      cache,
      ExperimentConfig(block_size=BLOCK_SIZE, memory_tokens=MEMORY_TOKENS),
    )


def test_full_sparse_kv_matches_standard_scores_for_one_and_two_calls() -> None:
  """Catch a causal-mask or absolute-offset bug while the bounded cache still holds all K/V."""
  context = MODEL.config.context
  half = context // 2
  source = native_input(TOKENIZER, context)
  first = source.block(0, half, "cpu")
  second = source.block(half, half, "cpu")
  options = ExperimentConfig(block_size=context, memory_tokens=2 * context)
  cache = SparseCache.empty(MODEL)
  native_first, _ = extend_native(MODEL, first, cache, options)
  native_second, _ = extend_native(MODEL, second, cache, options)
  standard_cache: list[tuple[torch.Tensor, torch.Tensor]] = []
  standard_first = MODEL.run(first, cache=standard_cache)
  standard_second = MODEL.run(second, offset=half, cache=standard_cache)

  torch.testing.assert_close(native_first @ MODEL.tokens.T, standard_first)
  torch.testing.assert_close(native_second @ MODEL.tokens.T, standard_second)
