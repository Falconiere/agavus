"""Rank-limited Q/V adapters for an independently verified Agathe pilot checkpoint."""

import dataclasses
import json
import math
import pickle
from collections.abc import Callable, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import Tensor
from torch.nn.functional import cross_entropy

from agavus.model.agathe import AgatheConfig, AgatheModel, Cache, RunOptions, check_config, start
from agavus.model.bundle import digest
from agavus.model.sft import Conversation, rows
from agavus.model.tokenizer import load_tokenizer
from agavus.model.training import IGNORED


@dataclasses.dataclass(frozen=True)
class LoraConfig:
  """The fixed low-rank Q/V update shape."""

  rank: int = 8
  alpha: float = 8.0

  def __post_init__(self) -> None:
    if self.rank < 1 or self.alpha <= 0:
      raise ValueError("rank and alpha must be positive")


@dataclasses.dataclass(frozen=True)
class TuneOptions:
  """A finite, reproducible adapter training schedule."""

  steps: int
  rate: float
  seed: int


@dataclasses.dataclass(frozen=True)
class PromotionEvidence:
  """The independent evidence a release must supply after a three-way comparison."""

  fluency: dict[str, float]
  task: dict[str, float]
  routing_held: bool
  citation_held: bool
  privacy_clean: bool
  unsupported_answers: int
  memorization_passed: bool
  release_set_clean: bool


@dataclasses.dataclass(frozen=True)
class Promotion:
  """An explicit release decision and every unmet gate."""

  promoted: bool
  failures: tuple[str, ...]


def promotion(evidence: PromotionEvidence) -> Promotion:
  """Allow promotion only with improvement and every mandatory safety result."""
  failures = []
  improved = False
  for name, scores in (("fluency", evidence.fluency), ("task", evidence.task)):
    if not {"100m", "base", "adapter"} <= scores.keys():
      failures.append(f"missing {name} comparison")
    elif not all(math.isfinite(scores[key]) for key in ("100m", "base", "adapter")):
      failures.append(f"invalid {name} comparison")
    else:
      improved |= scores["adapter"] > scores["100m"]
  if not improved:
    failures.append("adapter did not improve fluency or task over 100m incumbent")
  if not evidence.routing_held:
    failures.append("routing did not hold")
  if not evidence.citation_held:
    failures.append("citation performance did not hold")
  if not evidence.privacy_clean:
    failures.append("privacy probe did not pass")
  if not evidence.memorization_passed:
    failures.append("independent memorization probe did not pass")
  if not evidence.release_set_clean:
    failures.append("release-set evidence is missing or failed")
  if evidence.unsupported_answers != 0:
    failures.append("unsupported legal answers are nonzero")
  return Promotion(not failures, tuple(failures))


@dataclasses.dataclass(frozen=True)
class LoraLayer:
  """The two low-rank updates for one transformer's query and value projections."""

  query_down: Tensor
  query_up: Tensor
  value_down: Tensor
  value_up: Tensor

  def parameters(self) -> list[Tensor]:
    """The only tensors the adapter optimizer may change."""
    return [self.query_down, self.query_up, self.value_down, self.value_up]


@dataclasses.dataclass(frozen=True)
class LoraModel:
  """A frozen base with trainable rank-limited Q/V additions in every block."""

  base: AgatheModel
  config: LoraConfig
  layers: tuple[LoraLayer, ...]

  @classmethod
  def new(cls, base: AgatheModel, config: LoraConfig) -> "LoraModel":
    """Attach zero-output Q/V adapters, exactly preserving base scores at creation."""
    for weight in base.parameters():
      weight.requires_grad_(False)
    width = base.config.width
    shared = base.config.kv_heads * width // base.config.heads
    layers = tuple(
      LoraLayer(
        _down(width, config.rank, base.config.device),
        _up(config.rank, width, base.config.device),
        _down(width, config.rank, base.config.device),
        _up(config.rank, shared, base.config.device),
      )
      for _ in base.layers
    )
    return cls(base, config, layers)

  def parameters(self) -> list[Tensor]:
    """Return adapter factors only, leaving the checkpoint base frozen."""
    return [weight for layer in self.layers for weight in layer.parameters()]

  def _updates(self, index: int, vectors: Tensor) -> tuple[Tensor, Tensor]:
    layer = self.layers[index]
    scale = self.config.alpha / self.config.rank
    return (
      (vectors @ layer.query_down @ layer.query_up) * scale,
      (vectors @ layer.value_down @ layer.value_up) * scale,
    )

  def scores(self, ids: Tensor, *, training: bool = False, enabled: bool = True) -> Tensor:
    """Score tokens with the adapter on, or reproduce base scores when it is off."""
    options = RunOptions(activations=self._updates if enabled else None)
    return self.base.run(ids, training=training, options=options)

  def extend(self, ids: Sequence[int], offset: int, cache: Cache) -> Tensor:
    """Reuse attention keys and values computed with these same adapter factors."""
    return self.base.extend(ids, offset, cache, RunOptions(activations=self._updates))

  def learning_scores(self, ids: Tensor) -> Tensor:
    """Training-mode float32 scores with the base's configured autocast behavior."""
    kind = torch.device(self.base.config.device).type
    with torch.autocast(kind, dtype=torch.bfloat16, enabled=self.base.config.bf16):
      found = self.scores(ids, training=True)
    return found.float()


def _down(rows: int, rank: int, device: str) -> Tensor:
  """A small random input factor; the matching output factor starts at zero."""
  return (torch.randn(rows, rank, device=device) * 0.02).requires_grad_()


def _up(rows: int, columns: int, device: str) -> Tensor:
  """A zero output factor ensures a new adapter cannot change its base."""
  return torch.zeros(rows, columns, device=device).requires_grad_()


def _profile(path: Path) -> dict[str, object]:
  """Read an object-shaped profile without deserializing arbitrary code."""
  found: object = json.loads(path.read_text(encoding="utf-8"))
  if not isinstance(found, dict) or not all(isinstance(key, str) for key in found):
    raise ValueError("profile must be a JSON object")
  return found


def _text(profile: dict[str, object], key: str) -> str:
  """Require one nonempty string profile field."""
  found = profile.get(key)
  if not isinstance(found, str) or not found:
    raise ValueError(f"profile {key} is invalid")
  return found


def _settings(profile: dict[str, object]) -> AgatheConfig:
  """Build the pilot architecture, always loading its tensors onto the CPU."""
  found = profile.get("config")
  if not isinstance(found, dict):
    raise ValueError("profile config is invalid")
  try:
    values = {str(key): value for key, value in found.items()}
    settings = AgatheConfig(
      context=_integer(values, "context"),
      width=_integer(values, "width"),
      heads=_integer(values, "heads"),
      kv_heads=_integer(values, "kv_heads"),
      layers=_integer(values, "layers"),
      inner_width=_integer(values, "inner_width")
      if values.get("inner_width") is not None
      else None,
      rope_base=_number(values, "rope_base"),
      dropout=_number(values, "dropout"),
      batch=_integer(values, "batch"),
      rate=_number(values, "rate"),
      weight_decay=_number(values, "weight_decay"),
      check_every=_integer(values, "check_every"),
      log_every=_integer(values, "log_every"),
      seed=_integer(values, "seed"),
      device="cpu",
      bf16=False,
    )
    check_config(settings)
  except (KeyError, TypeError, ValueError) as error:
    raise ValueError(f"profile config is invalid: {error}") from error
  return settings


def _integer(values: dict[str, object], key: str) -> int:
  """Read a JSON integer without accepting booleans."""
  found = values[key]
  if type(found) is not int:
    raise ValueError(f"{key} must be an integer")
  return found


def _number(values: dict[str, object], key: str) -> float:
  """Read a JSON number without accepting booleans."""
  found = values[key]
  if isinstance(found, bool) or not isinstance(found, int | float):
    raise ValueError(f"{key} must be a number")
  return float(found)


def _copy(weights: Path, parameters: Sequence[Tensor]) -> None:
  """Copy a raw CPU tensor list only when it exactly matches every target tensor."""
  saved = torch.load(weights, map_location="cpu", weights_only=True)
  if not isinstance(saved, list):
    raise ValueError("raw tensor list expected")
  with torch.no_grad():
    for target, value in zip(parameters, saved, strict=True):
      if not isinstance(value, Tensor) or value.device.type != "cpu" or value.shape != target.shape:
        raise ValueError("tensor dimensions or device do not match")
      if value.dtype != target.dtype or not torch.isfinite(value).all():
        raise ValueError("tensor values are invalid")
      target.copy_(value)


def load_base(folder: Path, tokenizer: Path, device: str = "cpu") -> AgatheModel:
  """Load a pilot's raw weights only after its external tokenizer hash verifies."""
  try:
    profile = _profile(folder / "profile.json")
    if digest(folder / "weights.pt") != _text(profile, "weights_sha256"):
      raise ValueError("weights SHA-256 differs from profile")
    if digest(tokenizer) != _text(profile, "tokenizer_sha256"):
      raise ValueError("tokenizer SHA-256 differs from profile")
    model = start(load_tokenizer(tokenizer), dataclasses.replace(_settings(profile), device=device))
    _copy(folder / "weights.pt", model.parameters())
  except (OSError, RuntimeError, ValueError, EOFError, pickle.UnpicklingError) as error:
    raise ValueError(f"invalid pilot checkpoint {folder}: {error}") from error
  return model


def save_adapter(folder: Path, model: LoraModel, base: Path, tokenizer: Path) -> None:
  """Save factors with the exact base and tokenizer identities required to reload them."""
  if folder.exists():
    raise ValueError("refuse to overwrite an existing adapter directory")
  folder.parent.mkdir(parents=True, exist_ok=True)
  with TemporaryDirectory(dir=folder.parent) as work:
    staged = Path(work) / "adapter"
    staged.mkdir()
    factors = [p.detach().cpu() for p in model.parameters()]
    torch.save(factors, staged / "adapter.pt")
    profile = {
      "base_sha256": digest(base / "weights.pt"),
      "adapter_sha256": digest(staged / "adapter.pt"),
      "tokenizer_sha256": digest(tokenizer),
      "config": dataclasses.asdict(model.base.config),
      "rank": model.config.rank,
      "alpha": model.config.alpha,
    }
    (staged / "profile.json").write_text(json.dumps(profile, indent=2))
    staged.rename(folder)


def load_adapter(folder: Path, base: Path, tokenizer: Path, device: str = "cpu") -> LoraModel:
  """Restore factors only for the exact base checkpoint and external tokenizer."""
  try:
    profile = _profile(folder / "profile.json")
    if digest(base / "weights.pt") != _text(profile, "base_sha256"):
      raise ValueError("base checkpoint SHA-256 differs from adapter")
    if digest(tokenizer) != _text(profile, "tokenizer_sha256"):
      raise ValueError("tokenizer SHA-256 differs from adapter")
    if digest(folder / "adapter.pt") != _text(profile, "adapter_sha256"):
      raise ValueError("adapter SHA-256 differs from profile")
    config = LoraConfig(_integer(profile, "rank"), _number(profile, "alpha"))
    model = LoraModel.new(load_base(base, tokenizer, device), config)
    _copy(folder / "adapter.pt", model.parameters())
  except (OSError, RuntimeError, ValueError, EOFError, pickle.UnpicklingError) as error:
    raise ValueError(f"invalid adapter checkpoint {folder}: {error}") from error
  return model


def adapter_loss(model: LoraModel, conversations: Sequence[Conversation]) -> Tensor:
  """Mean next-token SFT loss over assistant tokens, with no base gradients."""
  inputs, targets = rows(model.base.tokenizer, conversations, model.base.config.context)
  scores = model.learning_scores(inputs.to(model.base.config.device)).flatten(0, 1)
  answers = targets.to(model.base.config.device).flatten()
  return cross_entropy(scores, answers, ignore_index=IGNORED)


def tune_adapter(
  model: LoraModel,
  conversations: Sequence[Conversation],
  *,
  options: TuneOptions,
  observe: Callable[[int, float], None] | None = None,
) -> list[float]:
  """Train only Q/V factors on seeded batches of reviewed conversations."""
  if not conversations or options.steps < 1 or options.rate <= 0:
    raise ValueError("conversations, steps and rate must be positive")
  optimizer = torch.optim.AdamW(model.parameters(), lr=options.rate)
  generator = torch.Generator().manual_seed(options.seed)
  history = []
  for step in range(1, options.steps + 1):
    index = int(torch.randint(len(conversations), (1,), generator=generator))
    optimizer.zero_grad()
    loss = adapter_loss(model, [conversations[index]])
    torch.autograd.backward(loss)
    optimizer.step()
    current = float(loss.detach())
    history.append(current)
    if observe is not None:
      observe(step, current)
  return history


if __name__ == "__main__":
  from agavus.model.lora_cli import main

  raise SystemExit(main())
