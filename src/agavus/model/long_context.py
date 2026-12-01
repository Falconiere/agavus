"""Bounded-memory, native-token long-context experiment for Agathe research.

This deliberately does not alter Agathe's 1024-token production checkpoint path.  It is an
experimental sparse attention runner: every native token gets its real absolute RoPE position,
while each layer retains a small set of actual historical keys and values plus the causal block.
It is not evidence that the model has useful million-token recall.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import torch
from tokenizers import Tokenizer
from torch import Tensor
from torch.nn.functional import rms_norm, scaled_dot_product_attention

from agavus.model.agathe import EPSILON, AgatheModel, Layer, _swiglu, rotary, rotate
from agavus.model.lora import load_base
from agavus.model.tokenizer import decode, encode

DEFAULT_LENGTHS = (1024, 4096, 8192, 1_000_000)
MINIMUM_LENGTH = 3
BATCH_DIMENSIONS = 2


@dataclass(frozen=True)
class ExperimentConfig:
  """Bound the costly current block and retained historical K/V slots."""

  block_size: int = 128
  memory_tokens: int = 64

  def __post_init__(self) -> None:
    if self.block_size < 1 or self.memory_tokens < 1:
      raise ValueError("block_size and memory_tokens must be positive")


@dataclass(frozen=True)
class InputProbe:
  """One marker inserted into the native stream at an absolute token position."""

  name: str
  position: int
  token_id: int
  question: str


@dataclass(frozen=True)
class NativeInput:
  """A deterministic one-pass native token stream with three observable markers."""

  length: int
  cycle: tuple[int, ...]
  probes: tuple[InputProbe, ...]

  def block(self, start: int, size: int, device: str) -> Tensor:
    """Materialize only a bounded range, retaining no million-token input tensor."""
    if start < 0 or size < 0 or start + size > self.length:
      raise ValueError("block lies outside native input")
    values = [self.cycle[(start + offset) % len(self.cycle)] for offset in range(size)]
    markers = {probe.position: probe.token_id for probe in self.probes}
    for offset in range(size):
      position = start + offset
      if position in markers:
        values[offset] = markers[position]
    return torch.tensor([values], dtype=torch.long, device=device)


@dataclass(frozen=True)
class ProbeEvidence:
  """A sampled, single-position score—not a claim of marker recall."""

  name: str
  position: int
  marker_token_id: int
  predicted_token: str
  score: float


@dataclass(frozen=True)
class RecallEvidence:
  """End-of-stream answer score for one embedded value; zero correct answers prove no quality."""

  name: str
  position: int
  expected_token: str
  predicted_token: str
  expected_score: float
  correct: bool


@dataclass(frozen=True)
class ExperimentResult:
  """Measured execution facts and explicitly non-quality evidence."""

  length: int
  processed_tokens: int
  seconds: float
  tokens_per_second: float
  max_attention_tokens: int
  peak_cache_tokens: int
  peak_tensor_bytes: int
  accepted: bool
  quality_demonstrated: bool
  probes: tuple[ProbeEvidence, ...]
  recall: tuple[RecallEvidence, ...]


@dataclass(frozen=True)
class _Memory:
  """Capped actual keys and values retained after a layer's current block."""

  keys: Tensor
  values: Tensor
  positions: Tensor

  def count(self) -> int:
    return int(self.positions.numel())

  def bytes(self) -> int:
    return (
      self.keys.numel() * self.keys.element_size()
      + self.values.numel() * self.values.element_size()
    )


@dataclass
class SparseCache:
  """Approximate conversation memory: capped actual K/V anchors, not a full KV transcript.

  It is safe to carry this object through successive prompt or decode calls.  A retained anchor
  has its original RoPE-rotated key and global position; discarded tokens are deliberately not
  recoverable, so continuity is bounded and no quality guarantee follows from acceptance.
  """

  memories: list[_Memory | None]
  next_offset: int = 0

  @classmethod
  def empty(cls, model: AgatheModel) -> "SparseCache":
    """Create a cache with one future bounded K/V state per transformer layer."""
    return cls([None] * len(model.layers))


def native_input(tokenizer: Tokenizer, length: int) -> NativeInput:
  """Make a native token stream whose beginning, middle, and end are independently visible."""
  if length < MINIMUM_LENGTH:
    raise ValueError("native input needs at least three tokens")
  cycle = tuple(encode(tokenizer, "entrada nativa longa sem recuperação externa "))
  if not cycle:
    raise ValueError("tokenizer did not encode the native input")
  marker_data = (
    ("beginning", 0, "ALFA", "Qual valor estava no começo?"),
    ("middle", length // 2, "BRAVO", "Qual valor estava no meio?"),
    ("end", length - 1, "CHARLIE", "Qual valor estava no fim?"),
  )
  chosen: set[int] = set()
  probes = []
  for name, position, value, question in marker_data:
    marker = _marker_id(tokenizer, value, cycle, chosen)
    chosen.add(marker)
    probes.append(InputProbe(name, position, marker, question))
  return NativeInput(length, cycle, tuple(probes))


def _marker_id(tokenizer: Tokenizer, value: str, fallback: tuple[int, ...], used: set[int]) -> int:
  """Choose a real tokenizer id for a marker without adding vocabulary or injected retrieval."""
  found = encode(tokenizer, f" {value} ")
  for token_id in reversed(found):
    if token_id not in used and decode(tokenizer, [token_id]).strip():
      return token_id
  for token_id in fallback:
    if token_id not in used and decode(tokenizer, [token_id]).strip():
      return token_id
  raise ValueError("tokenizer has too few distinct ids for native probes")


def run_native(
  model: AgatheModel, source: NativeInput, options: ExperimentConfig
) -> ExperimentResult:
  """Stream all native tokens through sparse causal layers and score only three probe vectors."""
  started = perf_counter()
  cache = SparseCache.empty(model)
  evidence: list[ProbeEvidence] = []
  maximum, peak_cache, peak_bytes = 0, 0, 0
  with torch.no_grad():
    for start in range(0, source.length, options.block_size):
      size = min(options.block_size, source.length - start)
      ids = source.block(start, size, model.config.device)
      vectors, used = extend_native(model, ids, cache, options, offset=start)
      maximum = max(maximum, used)
      current_cache = sum(memory.count() for memory in cache.memories if memory is not None)
      peak_cache = max(peak_cache, current_cache)
      peak_bytes = max(peak_bytes, _tensor_bytes(vectors, cache.memories))
      evidence.extend(_block_probes(model, source, vectors, start, size))
  seconds = perf_counter() - started
  recall = _recall_from_end(model, source, cache, options)
  return ExperimentResult(
    source.length,
    source.length,
    seconds,
    source.length / max(seconds, 1e-12),
    maximum,
    peak_cache,
    peak_bytes,
    len(evidence) == len(source.probes) and len(recall) == len(source.probes),
    False,
    tuple(evidence),
    tuple(recall),
  )


def extend_native(
  model: AgatheModel,
  ids: Tensor,
  cache: SparseCache,
  options: ExperimentConfig,
  *,
  offset: int | None = None,
) -> tuple[Tensor, int]:
  """Extend one logical conversation without resetting its bounded K/V anchor state."""
  if ids.ndim != BATCH_DIMENSIONS or ids.shape[0] != 1 or ids.shape[1] < 1:
    raise ValueError("ids must be one nonempty batch row")
  if ids.shape[1] > options.block_size:
    raise ValueError("ids exceed block_size; callers must stream bounded chunks")
  start = cache.next_offset if offset is None else offset
  if start != cache.next_offset:
    raise ValueError("native extensions must be contiguous")
  vectors, updated, attended = _run_block(model, ids, start, cache.memories, options.memory_tokens)
  cache.memories = updated
  cache.next_offset += int(ids.shape[1])
  return vectors, attended


def _run_block(
  model: AgatheModel,
  ids: Tensor,
  offset: int,
  memories: list[_Memory | None],
  memory_tokens: int,
) -> tuple[Tensor, list[_Memory | None], int]:
  """Run one causal block and replace every layer cache with capped real K/V anchors."""
  vectors = model.tokens[ids]
  positions = torch.arange(offset, offset + ids.shape[1], device=ids.device)
  updated: list[_Memory | None] = []
  maximum = 0
  for layer, memory in zip(model.layers, memories, strict=True):
    normalized = rms_norm(vectors, (model.config.width,), layer.attn_gain, EPSILON)
    gathered, keys, values, attended = _sparse_attention(
      layer, normalized, model, positions, memory
    )
    maximum = max(maximum, attended)
    vectors = vectors + gathered
    thought = _swiglu(layer, rms_norm(vectors, (model.config.width,), layer.mlp_gain, EPSILON))
    vectors = vectors + thought
    updated.append(_retain(memory, keys, values, positions, memory_tokens))
  return rms_norm(vectors, (model.config.width,), model.gain, EPSILON), updated, maximum


def _sparse_attention(
  layer: Layer, vectors: Tensor, model: AgatheModel, positions: Tensor, memory: _Memory | None
) -> tuple[Tensor, Tensor, Tensor, int]:
  """Attend to a bounded historical anchor set and causally to the current native block."""
  config = model.config
  batch, length, width = vectors.shape
  size = width // config.heads
  cos, sin = rotary(size, positions, config.rope_base)
  query = rotate(_heads(vectors, layer.query, config.heads, size), cos, sin)
  keys = rotate(_heads(vectors, layer.key, config.kv_heads, size), cos, sin)
  values = _heads(vectors, layer.value, config.kv_heads, size)
  previous = 0 if memory is None else memory.count()
  history_keys = keys if memory is None else torch.cat((memory.keys, keys), dim=2)
  history_values = values if memory is None else torch.cat((memory.values, values), dim=2)
  group = config.heads // config.kv_heads
  attended = scaled_dot_product_attention(
    query,
    history_keys.repeat_interleave(group, dim=1),
    history_values.repeat_interleave(group, dim=1),
    attn_mask=_causal_mask(length, previous, vectors.device),
    is_causal=False,
  )
  merged = attended.transpose(1, 2).reshape(batch, length, width) @ layer.mix
  return merged, keys, values, previous + length


def _heads(vectors: Tensor, weights: Tensor, count: int, size: int) -> Tensor:
  """Project a block into its grouped-attention heads."""
  batch, length, _ = vectors.shape
  return (vectors @ weights).view(batch, length, count, size).transpose(1, 2)


def _causal_mask(length: int, previous: int, device: torch.device) -> Tensor:
  """Allow every retained past anchor and only non-future positions in this block."""
  mask = torch.zeros((length, previous + length), device=device)
  future = torch.ones((length, length), dtype=torch.bool, device=device).triu(1)
  mask[:, previous:] = mask[:, previous:].masked_fill(future, float("-inf"))
  return mask


def _retain(
  memory: _Memory | None,
  keys: Tensor,
  values: Tensor,
  positions: Tensor,
  limit: int,
) -> _Memory:
  """Keep recent keys and evenly dilated real anchors; never synthesize an averaged token."""
  if memory is None:
    all_keys, all_values, all_positions = keys, values, positions
  else:
    all_keys = torch.cat((memory.keys, keys), dim=2)
    all_values = torch.cat((memory.values, values), dim=2)
    all_positions = torch.cat((memory.positions, positions))
  indexes = _retained_indexes(int(all_positions.numel()), limit, all_positions.device)
  return _Memory(all_keys[:, :, indexes], all_values[:, :, indexes], all_positions[indexes])


def _retained_indexes(count: int, limit: int, device: torch.device) -> Tensor:
  """Select bounded beginning-to-end anchors with a protected recent half."""
  if count <= limit:
    return torch.arange(count, device=device)
  recent = max(1, limit // 2)
  old = limit - recent
  head = torch.linspace(0, count - recent - 1, old, device=device).round().long()
  tail = torch.arange(count - recent, count, device=device)
  return torch.cat((head, tail))


def _tensor_bytes(vectors: Tensor, memories: list[_Memory | None]) -> int:
  """Report live experiment tensors, not allocator-reserved process memory."""
  return vectors.numel() * vectors.element_size() + sum(
    memory.bytes() for memory in memories if memory is not None
  )


def _block_probes(
  model: AgatheModel, source: NativeInput, vectors: Tensor, start: int, size: int
) -> list[ProbeEvidence]:
  """Create three small vocab vectors only at the declared observational probes."""
  found = []
  for probe in source.probes:
    if not start <= probe.position < start + size:
      continue
    scores = vectors[0, probe.position - start] @ model.tokens.T
    token_id = int(scores.argmax())
    token = decode(model.tokenizer, [token_id]) or f"<token:{token_id}>"
    found.append(
      ProbeEvidence(probe.name, probe.position, probe.token_id, token, float(scores[token_id]))
    )
  return found


def _recall_from_end(
  model: AgatheModel, source: NativeInput, cache: SparseCache, options: ExperimentConfig
) -> list[RecallEvidence]:
  """Ask three independent Portuguese questions from the completed native state.

  Each question gets a shallow cache copy because every extension replaces tensors instead of
  mutating them.  Thus the three answers inspect the same final sparse state rather than each
  other's question text.
  """
  found = []
  with torch.no_grad():
    for probe in source.probes:
      ids = torch.tensor([encode(model.tokenizer, probe.question)], device=model.config.device)
      if ids.shape[1] > options.block_size:
        raise ValueError("recall question exceeds block_size")
      question_cache = SparseCache(list(cache.memories), cache.next_offset)
      vectors, _ = extend_native(model, ids, question_cache, options)
      scores = vectors[0, -1] @ model.tokens.T
      predicted_id = int(scores.argmax())
      expected = decode(model.tokenizer, [probe.token_id]) or f"<token:{probe.token_id}>"
      predicted = decode(model.tokenizer, [predicted_id]) or f"<token:{predicted_id}>"
      found.append(
        RecallEvidence(
          probe.name,
          probe.position,
          expected,
          predicted,
          float(scores[probe.token_id]),
          predicted_id == probe.token_id,
        )
      )
  return found


def save_metrics(results: list[ExperimentResult], output: Path) -> None:
  """Atomically save isolated benchmark facts under ignored lab data."""
  output.parent.mkdir(parents=True, exist_ok=True)
  staged = output.with_suffix(".partial")
  record = {"quality_claim": False, "runs": [asdict(row) for row in results]}
  staged.write_text(json.dumps(record, indent=2))
  staged.replace(output)


def main(argv: list[str] | None = None) -> int:
  """Run the checkpoint read-only at ordinary and experimental native input lengths."""
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", type=Path, required=True)
  parser.add_argument("--tokenizer", type=Path, required=True)
  parser.add_argument("--length", type=int, action="append", dest="lengths")
  parser.add_argument("--block-size", type=int, default=128)
  parser.add_argument("--memory-tokens", type=int, default=64)
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--output", type=Path, default=Path("data/lab/long-context/metrics.json"))
  options = parser.parse_args(argv)
  config = ExperimentConfig(options.block_size, options.memory_tokens)
  lengths = tuple(options.lengths) if options.lengths else DEFAULT_LENGTHS
  if any(length < MINIMUM_LENGTH for length in lengths):
    raise ValueError("each length must be at least three")
  model = load_base(options.checkpoint, options.tokenizer, options.device)
  results = [run_native(model, native_input(model.tokenizer, length), config) for length in lengths]
  save_metrics(results, options.output)
  print(json.dumps({"output": str(options.output), "runs": [asdict(row) for row in results]}))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
