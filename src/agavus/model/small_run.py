"""Train the one-million-parameter local Agathe on an exact budget of public tokens."""

import argparse
import json
import math
from collections.abc import Iterator
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor
from torch.optim import AdamW

from agavus.config.settings import load_settings
from agavus.model.agathe import AgatheConfig, AgatheModel, hidden_size, start
from agavus.model.bundle import digest
from agavus.model.depth_pilot import _loss, _optimizer, _progress, _resume, _step, _write
from agavus.model.pilot_data import public_tokens
from agavus.model.tokenizer import TOKENIZER_FILE, load_tokenizer
from agavus.model.training import synchronize

BUDGET = 1_000_000
PARAMETERS = 1_003_156


def small_config(device: str) -> AgatheConfig:
  """Keep the existing vocabulary and context with eleven narrow residual blocks."""
  return AgatheConfig(width=28, heads=2, kv_heads=1, layers=11, batch=1, device=device)


def prepare(data_dir: Path, output: Path, budget: int, *, repeat: bool = False) -> None:
  """Export only the public statutes needed to predict exactly budget next tokens."""
  if budget < 1:
    raise ValueError("token budget must be positive")
  tokenizer = data_dir / TOKENIZER_FILE
  train, validation = public_tokens(
    data_dir, load_tokenizer(tokenizer), budget + 1, allow_short=repeat
  )
  output.parent.mkdir(parents=True, exist_ok=True)
  temporary = output.with_suffix(".partial")
  torch.save(
    {
      "train": torch.tensor(train)
      .repeat(math.ceil((budget + 1) / len(train)))[: budget + 1]
      .clone(),
      "first_pass_targets": len(train) - 1,
      "validation": torch.tensor([validation]),
      "tokenizer_sha256": digest(tokenizer),
    },
    temporary,
  )
  temporary.replace(output)


@dataclass(frozen=True)
class Growth:
  """A verified checkpoint and its exact original public stream."""

  parent: Path
  prior_corpus: Path
  layers: int
  batch: int
  device: str
  inner_width: int | None = None


def _grow(
  tokenizer: Path, growth: Growth, data: dict[str, Tensor], device: str
) -> tuple[AgatheModel, AdamW, int, str]:
  profile = json.loads((growth.parent / "profile.json").read_text())
  previous = int(profile["processed_tokens"])
  weights = growth.parent / "weights.pt"
  if (
    profile["checkpoint"] != "verified"
    or not profile["resume_verified"]
    or profile["tokenizer_sha256"] != digest(tokenizer)
    or profile["weights_sha256"] != digest(weights)
    or profile["data_sha256"] != digest(growth.prior_corpus)
    or growth.layers <= profile["layers"]
    or growth.batch < 1
  ):
    raise ValueError("incompatible parent checkpoint or growth configuration")
  old_data = torch.load(growth.prior_corpus, weights_only=True, map_location="cpu")
  if not torch.equal(old_data["train"], data["train"][: previous + 1]) or not torch.equal(
    old_data["validation"], data["validation"]
  ):
    raise ValueError("parent stream prefix or validation window changed")
  original = start(
    load_tokenizer(tokenizer), replace(AgatheConfig(**profile["config"]), device=device)
  )
  old_optimizer = _optimizer(original)
  saved = torch.load(weights, weights_only=True, map_location="cpu")
  with torch.no_grad():
    for weight, value in zip(original.parameters(), saved, strict=True):
      weight.copy_(value)
  old_optimizer.load_state_dict(
    torch.load(growth.parent / "optimizer.pt", weights_only=True, map_location="cpu")
  )
  cfg = replace(
    original.config,
    layers=growth.layers,
    batch=growth.batch,
    inner_width=growth.inner_width or original.config.inner_width,
  )
  model, optimizer = _expanded(original, old_optimizer, cfg)
  with torch.no_grad():
    probe = data["validation"][:, :16].to(device)
    torch.testing.assert_close(original.scores(probe), model.scores(probe), atol=1e-4, rtol=1e-4)
  return model, optimizer, previous, str(profile["weights_sha256"])


def _expanded(
  original: AgatheModel, old_optimizer: AdamW, cfg: AgatheConfig
) -> tuple[AgatheModel, AdamW]:
  """Embed trained channels and their Adam moments in a larger equivalent residual network."""
  model = start(original.tokenizer, cfg)
  optimizer = _optimizer(model)
  with torch.no_grad():
    for layer in model.layers:
      layer.down.zero_()
    for layer in model.layers[len(original.layers) :]:
      layer.mix.zero_()
    old_layers = original.parameters()[1:-1]
    new_layers = [
      weight for layer in model.layers[: len(original.layers)] for weight in layer.parameters()
    ]
    for old, new in zip(
      [original.tokens, *old_layers, original.gain],
      [model.tokens, *new_layers, model.gain],
      strict=True,
    ):
      if any(n < o for n, o in zip(new.shape, old.shape, strict=True)):
        raise ValueError("growth cannot remove trained channels")
      prefix = tuple(slice(0, size) for size in old.shape)
      new[prefix].copy_(old)
      for key, value in old_optimizer.state[old].items():
        if value.ndim and old.shape != new.shape:
          padded = torch.zeros_like(new)
          padded[prefix].copy_(value)
          optimizer.state[new][key] = padded
        else:
          optimizer.state[new][key] = value
  return model, optimizer


def _windows(ids: Tensor, context: int, batch: int) -> Iterator[Tensor]:
  """Consecutive, overlapping-by-one rows including the exact final partial row."""
  total = len(ids) - 1
  full = total // context
  for first in range(0, full, batch):
    stop = min(first + batch, full)
    yield ids[first * context : stop * context + 1].unfold(0, context + 1, context)
  if total % context:
    yield ids[full * context :].unsqueeze(0)


def train(tokenizer: Path, corpus: Path, out: Path, execution: str | Growth, budget: int) -> None:
  """Train to the cumulative token budget, verify continuation, then save the profile."""
  growth = execution if isinstance(execution, Growth) else None
  device = execution if isinstance(execution, str) else execution.device
  cfg = small_config(device)
  data = torch.load(corpus, weights_only=True, map_location="cpu")
  train_ids: Tensor = data["train"]
  validation: Tensor = data["validation"].long().to(device)
  words = digest(tokenizer)
  if (
    words != data["tokenizer_sha256"]
    or train_ids.ndim != 1
    or len(train_ids) != budget + 1
    or budget < 1
    or validation.shape != (1, cfg.context + 1)
  ):
    raise ValueError("incompatible tokenizer, token budget or validation window")
  previous, parent_sha = 0, ""
  if growth is None:
    model = start(load_tokenizer(tokenizer), cfg)
    if model.size() != PARAMETERS:
      raise ValueError("small model requires the original 32,768-token vocabulary")
    optimizer = _optimizer(model)
  else:
    model, optimizer, previous, parent_sha = _grow(tokenizer, growth, data, device)
    cfg = model.config
    if budget <= previous:
      raise ValueError("new budget must exceed the parent token count")
  out.mkdir(parents=True, exist_ok=False)
  record: dict[str, object] = {
    "candidate": "one-million" if growth is None else out.name,
    "previous_tokens": previous,
    "parent_weights_sha256": parent_sha,
    "layers": cfg.layers,
    "width": cfg.width,
    "hidden": cfg.inner_width or hidden_size(cfg.width),
    "first_pass_targets": data.get("first_pass_targets", budget),
    "heads": cfg.heads,
    "kv_heads": cfg.kv_heads,
    "parameters": model.size(),
    "config": asdict(cfg),
    "tokenizer_sha256": words,
    "data_sha256": digest(corpus),
    "target_tokens": budget,
    "processed_tokens": previous,
    "tokens_per_second": None,
    "checkpoint": "pending",
    "validation_loss": None,
  }
  _progress(out, record, "training")
  ids = train_ids[previous:].long().to(device)
  _train_windows(model, optimizer, ids, out, record)
  with torch.no_grad():
    record["validation_loss"] = float(_loss(model, validation))
  _progress(out, record, "checkpoint")
  if not _resume(model, optimizer, ids[: cfg.context + 1].unsqueeze(0), out):
    raise ValueError("resumed next update differs")
  record.update(
    checkpoint="verified", resume_verified=True, weights_sha256=digest(out / "weights.pt")
  )
  _progress(out, record, "complete")
  _write(out / "profile.json", record)


def _train_windows(
  model: AgatheModel,
  optimizer: AdamW,
  ids: Tensor,
  out: Path,
  record: dict[str, object],
) -> None:
  synchronize(model.config.device)
  began = last_report = perf_counter()
  previous = record["previous_tokens"]
  assert isinstance(previous, int)
  done = 0
  for steps, row in enumerate(_windows(ids, model.config.context, model.config.batch), 1):
    loss = _step(model, optimizer, row)
    done += row.size(0) * (row.size(1) - 1)
    if perf_counter() - last_report >= 1 or done == len(ids) - 1:
      if not math.isfinite(float(loss)):
        raise ValueError(f"nonfinite loss at token {previous + done}")
      last_report = perf_counter()
      record.update(
        processed_tokens=previous + done,
        tokens_per_second=done / (last_report - began),
        training_seconds=last_report - began,
        optimizer_steps=steps,
      )
      _progress(out, record, "training")


def main() -> None:
  """Prepare locally or train from a verified public-only token export."""
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("action", choices=("prepare", "train"))
  parser.add_argument("--corpus", type=Path, required=True)
  parser.add_argument("--tokens", type=int, default=BUDGET)
  parser.add_argument("--out", type=Path)
  parser.add_argument("--tokenizer", type=Path)
  parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
  parser.add_argument(
    "--repeat", action="store_true", help="allow another pass over the training split"
  )
  parser.add_argument("--inner-width", type=int)
  parser.add_argument("--parent", type=Path)
  parser.add_argument("--prior-corpus", type=Path)
  parser.add_argument("--layers", type=int)
  parser.add_argument("--batch", type=int, default=1)
  args = parser.parse_args()
  if args.action == "prepare":
    prepare(load_settings().data_dir, args.corpus, args.tokens, repeat=args.repeat)
  elif args.tokenizer is None or args.out is None:
    parser.error("train requires --tokenizer and a new --out directory")
  else:
    growth = None
    if any(
      value is not None for value in (args.parent, args.prior_corpus, args.layers, args.inner_width)
    ):
      if None in (args.parent, args.prior_corpus, args.layers):
        parser.error("growth requires --parent, --prior-corpus and --layers")
      growth = Growth(
        args.parent, args.prior_corpus, args.layers, args.batch, args.device, args.inner_width
      )
    elif args.batch != 1:
      parser.error("the initial baseline uses batch one")
    train(args.tokenizer, args.corpus, args.out, growth or args.device, args.tokens)


if __name__ == "__main__":
  main()
