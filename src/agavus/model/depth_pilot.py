"""Controlled local Agathe depth comparison. Run one candidate per fresh process."""

import argparse
import ctypes
import json
import math
import os
import platform
import resource
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor
from torch.nn.functional import cross_entropy
from torch.optim import AdamW

from agavus.model.agathe import (
  AgatheConfig,
  AgatheModel,
  Cache,
  RunOptions,
  framed,
  hidden_size,
  start,
)
from agavus.model.bundle import digest
from agavus.model.tokenizer import VOCAB_SIZE, load_tokenizer
from agavus.model.training import synchronize

WARMUP = 5
TIMED = 20
TIE_RATIO = 1.05
PROMPT = "Quais medidas protetivas de urgência estão previstas na Lei Maria da Penha?"
DECODE = 16


@dataclass(frozen=True)
class Shape:
  """Architecture and its independently calculated number of trainable parameters."""

  name: str
  config: AgatheConfig
  parameters: int


def candidates(device: str) -> list[Shape]:
  """Both approved candidates with tied token tables and two gains per block."""
  result = []
  for name, layers, width, heads, kv in (("wide", 22, 2048, 32, 8), ("deep", 40, 1536, 24, 6)):
    config = AgatheConfig(
      width=width, heads=heads, kv_heads=kv, layers=layers, batch=1, device=device
    )
    inner = 2 * width + 2 * width**2 + 2 * width * kv * 64 + 3 * width * hidden_size(width)
    result.append(Shape(name, config, width * (VOCAB_SIZE + 1) + layers * inner))
  return result


def _number(record: Mapping[str, object], key: str) -> float:
  value = record[key]
  if not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
    raise ValueError(f"invalid profile measurement: {key}")
  return float(value)


def winner(reports: Sequence[Mapping[str, object]]) -> str:
  """Choose a stable candidate, breaking a throughput tie by memory then decode speed."""
  usable = [report for report in reports if report["stable"] is True]
  if not usable:
    raise ValueError("neither candidate passed the stability checks")
  fastest = max(_number(r, "tokens_per_second") for r in usable)
  close = [
    r
    for r in usable
    if fastest < TIE_RATIO * _number(r, "tokens_per_second")
    or _number(r, "tokens_per_second") == fastest
  ]
  best = min(
    close, key=lambda r: (_number(r, "peak_memory_bytes"), -_number(r, "cached_tokens_per_second"))
  )
  return str(best["candidate"])


def _write(path: Path, record: Mapping[str, object]) -> None:
  stage = path.with_suffix(".tmp")
  stage.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
  stage.replace(path)


def _peak() -> int:
  if sys.platform == "darwin":
    # Darwin rusage_info_v4: UUID, 28 uint64 counters, lifetime max footprint, 6 counters.
    info = (ctypes.c_uint64 * 37)()
    if ctypes.CDLL(None).proc_pid_rusage(os.getpid(), 4, ctypes.byref(info)) != 0:
      raise OSError("could not read process physical footprint")
    return int(info[30])
  return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)


def _progress(out: Path, record: dict[str, object], stage: str) -> None:
  record.update(stage=stage, updated_at=datetime.now(UTC).isoformat(), peak_memory_bytes=_peak())
  _write(out / "progress.json", record)


def _loss(model: AgatheModel, row: Tensor, residuals: dict[int, Tensor] | None = None) -> Tensor:
  with torch.autocast(
    torch.device(model.config.device).type, dtype=torch.bfloat16, enabled=model.config.bf16
  ):
    logits = model.run(row[:, :-1], training=True, options=RunOptions(residuals=residuals))
  if model.config.bf16 and logits.dtype != torch.bfloat16:
    raise RuntimeError("requested bfloat16 autocast did not reach the output projection")
  return cross_entropy(logits.float().flatten(0, 1), row[:, 1:].flatten())


def _gradients(model: AgatheModel, loss: Tensor) -> None:
  weights = model.parameters()
  for p, g in zip(weights, torch.autograd.grad(loss, weights), strict=True):
    p.grad = g


def _step(model: AgatheModel, optimizer: AdamW, row: Tensor) -> Tensor:
  optimizer.zero_grad(set_to_none=True)
  loss = _loss(model, row)
  _gradients(model, loss)
  optimizer.step()
  return loss.detach()


def _optimizer(model: AgatheModel) -> AdamW:
  weights = model.parameters()
  groups: list[dict[str, object]] = [
    {"params": [w for w in weights if w.ndim > 1]},
    {"params": [w for w in weights if w.ndim == 1], "weight_decay": 0.0},
  ]
  return AdamW(
    groups,
    lr=model.config.rate,
    weight_decay=model.config.weight_decay,
    foreach=False,
  )


def _diagnose(model: AgatheModel, validation: Tensor) -> tuple[list[dict[str, object]], float]:
  """Measure every block gradient and the first/middle/last post-residual activation."""
  layers = model.layers
  chosen = {0, len(layers) // 2, len(layers) - 1}
  residuals = dict.fromkeys(chosen, validation)
  loss = _loss(model, validation, residuals)
  _gradients(model, loss)
  blocks: list[dict[str, object]] = []
  for i, layer in enumerate(layers):
    grads = [w.grad for w in layer.parameters()]
    norms = [g.detach().norm() for g in grads if g is not None]
    norm = float(torch.stack(norms).norm()) if norms else 0.0
    ok = len(norms) == len(grads) and math.isfinite(norm) and norm > 0
    rms = float(residuals[i].square().mean().sqrt()) if i in chosen else None
    blocks.append(
      {
        "block": i + 1,
        "gradient_norm": norm if math.isfinite(norm) else None,
        "finite_nonzero_gradient": ok,
        "activation_rms": rms,
      }
    )
  return blocks, float(loss.detach())


def _probe(model: AgatheModel) -> dict[str, object]:
  device = model.config.device
  ids = framed(model.tokenizer, PROMPT)[:-1][-model.config.context :]
  cache: Cache = []
  synchronize(device)
  began = perf_counter()
  scores = model.extend(ids, 0, cache)
  synchronize(device)
  prompt_seconds = perf_counter() - began
  began = perf_counter()
  for i in range(DECODE):
    scores = model.extend([int(scores.argmax())], len(ids) + i, cache)
  synchronize(device)
  decode_rate = DECODE / (perf_counter() - began)
  prefix, tail = ids[:-1], ids[-1:]
  cache = []
  earlier = model.extend(prefix, 0, cache)
  cached = model.extend(tail, len(prefix), cache)
  with torch.no_grad():
    full = model.scores(torch.tensor([ids], device=device))[0]
  return {
    "prompt": PROMPT,
    "prompt_tokens": len(ids),
    "prompt_seconds": prompt_seconds,
    "cached_tokens_per_second": decode_rate,
    "causal_verified": torch.allclose(earlier, full[-2], rtol=1e-4, atol=1e-4),
    "cache_verified": torch.allclose(cached, full[-1], rtol=1e-4, atol=1e-4),
  }


def _resume(model: AgatheModel, optimizer: AdamW, row: Tensor, out: Path) -> bool:
  """Resume step 26 from disk and compare its scores to the uninterrupted update."""
  torch.save([p.detach().cpu() for p in model.parameters()], out / "weights.pt")
  torch.save(optimizer.state_dict(), out / "optimizer.pt")
  _step(model, optimizer, row)
  ids = row[:, :4]
  with torch.no_grad():
    expected = model.scores(ids).cpu()
    saved = torch.load(out / "weights.pt", weights_only=True, mmap=True)
    for p, restored in zip(model.parameters(), saved, strict=True):
      p.copy_(restored)
  optimizer.zero_grad(set_to_none=True)
  optimizer.state.clear()
  optimizer.load_state_dict(torch.load(out / "optimizer.pt", weights_only=True, map_location="cpu"))
  _step(model, optimizer, row)
  with torch.no_grad():
    return torch.allclose(expected, model.scores(ids).cpu(), atol=1e-5, rtol=1e-5)


def _timed_steps(
  model: AgatheModel, optimizer: AdamW, rows: Tensor, out: Path, record: dict[str, object]
) -> tuple[list[float], list[float]]:
  durations = []
  losses = []
  for i, row in enumerate(rows):
    synchronize(model.config.device)
    began = perf_counter()
    loss = _step(model, optimizer, row.unsqueeze(0))
    synchronize(model.config.device)
    elapsed = perf_counter() - began
    losses.append(float(loss))
    if i >= WARMUP:
      durations.append(elapsed)
      record["tokens_per_second"] = len(durations) * model.config.context / sum(durations)
    record["processed_tokens"] = (i + 1) * model.config.context
    _progress(out, record, "warmup" if i < WARMUP else "timing")
  return durations, losses


def run_candidate(shape: Shape, tokenizer: Path, batches: Path, out: Path) -> None:
  """Measure the frozen batches and write a reloadable step-25 checkpoint."""
  out.mkdir(parents=True, exist_ok=False)
  config = shape.config
  torch.manual_seed(config.seed)
  record: dict[str, object] = {
    "candidate": shape.name,
    "config": asdict(config),
    "width": config.width,
    "hidden": hidden_size(config.width),
    "layers": config.layers,
    "heads": config.heads,
    "kv_heads": config.kv_heads,
    "parameters": shape.parameters,
    "processed_tokens": 0,
    "checkpoint": "pending",
    "tokens_per_second": None,
    "validation_loss": None,
    "tokenizer_sha256": digest(tokenizer),
    "batches_sha256": digest(batches),
    "precision": "bfloat16 autocast" if config.bf16 else "float32",
    "optimizer": "AdamW",
    "torch": str(torch.__version__),
    "host": platform.node(),
    "os": platform.platform(),
    "peak_memory_metric": "Darwin peak physical footprint"
    if sys.platform == "darwin"
    else "peak RSS",
  }
  _progress(out, record, "initializing")
  model = start(load_tokenizer(tokenizer), config)
  if model.size() != shape.parameters:
    raise ValueError(f"instantiated {model.size()} parameters, expected {shape.parameters}")
  inputs = torch.load(batches, weights_only=True, map_location="cpu")
  rows, val = (inputs[k].long().to(config.device) for k in ("train", "validation"))
  if rows.shape != (TIMED + WARMUP, config.context + 1) or val.shape != (1, config.context + 1):
    raise ValueError("incorrect fixed batch dimensions")
  optimizer = _optimizer(model)
  durations, losses = _timed_steps(model, optimizer, rows, out, record)
  train_peak = _peak()
  _progress(out, record, "diagnostics")
  optimizer.zero_grad(set_to_none=True)
  blocks, validation_loss = _diagnose(model, val)
  optimizer.zero_grad(set_to_none=True)
  record.update(_probe(model))
  record["validation_loss"] = validation_loss
  _progress(out, record, "checkpoint")
  resumed = _resume(model, optimizer, rows[:1], out)
  stable = all(math.isfinite(x) for x in [*losses, validation_loss]) and resumed
  stable = stable and all(b["finite_nonzero_gradient"] for b in blocks)
  record.update(
    blocks=blocks,
    validation_loss=validation_loss,
    resume_verified=resumed,
    timed_tokens=TIMED * config.context,
    timed_seconds=sum(durations),
    step_seconds=durations,
    checkpoint="verified" if resumed else "failed",
    weights_sha256=digest(out / "weights.pt"),
    stable=bool(stable and record["cache_verified"] and record["causal_verified"]),
  )
  record.update(
    stage="complete",
    updated_at=datetime.now(UTC).isoformat(),
    peak_memory_bytes=train_peak,
    checkpoint_peak_memory_bytes=_peak(),
  )
  _write(out / "progress.json", record)
  _write(out / "profile.json", record)


def summarize(folder: Path, train_tokens: int) -> dict[str, object]:
  """Compare only matched runs, extrapolating training compute at the winner's measured rate."""
  if train_tokens < 1:
    raise ValueError("provide the deduplicated training-split token count")
  reports = [json.loads((folder / s.name / "profile.json").read_text()) for s in candidates("cpu")]
  first, second = reports
  for key in (
    "batches_sha256",
    "tokenizer_sha256",
    "torch",
    "host",
    "os",
    "optimizer",
    "precision",
    "timed_tokens",
    "prompt",
    "peak_memory_metric",
  ):
    if first.get(key) is None or first[key] != second.get(key):
      raise ValueError(f"mismatched profile control: {key}")
  for report, shape in zip(reports, candidates(first["config"]["device"]), strict=True):
    if (report["candidate"], report["parameters"], AgatheConfig(**report["config"])) != (
      shape.name,
      shape.parameters,
      shape.config,
    ) or report["timed_tokens"] != TIMED * shape.config.context:
      raise ValueError("incompatible shape or timed token budget")
  selected = winner(reports)
  rate = next(_number(r, "tokens_per_second") for r in reports if r["candidate"] == selected)
  return {
    "selected": selected,
    "training_tokens": train_tokens,
    "one_pass_hours": train_tokens / rate / 3600,
    "two_billion_days": 2e9 / rate / 86400,
    "five_billion_days": 5e9 / rate / 86400,
  }


def main() -> None:
  """Run one of the matched architectures in a fresh process."""
  parser = argparse.ArgumentParser(description=__doc__)
  if sys.argv[1:2] == ["compare"]:
    parser.add_argument("compare", choices=["compare"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("train_tokens", type=int)
    args = parser.parse_args()
    print(json.dumps(summarize(args.folder, args.train_tokens), indent=2))
    return
  parser.add_argument("candidate", choices=("wide", "deep"))
  parser.add_argument("--device", default="cpu", choices=("cpu", "mps"))
  parser.add_argument("--bf16", action="store_true", help="measure mixed-precision training")
  for item in ("tokenizer", "batches", "out"):
    parser.add_argument(f"--{item}", type=Path, required=True)
  args = parser.parse_args()
  shape = next(s for s in candidates(args.device) if s.name == args.candidate)
  run_candidate(
    replace(shape, config=replace(shape.config, bf16=args.bf16)),
    args.tokenizer,
    args.batches,
    args.out,
  )


if __name__ == "__main__":
  main()
