"""Fine-tune a local pilot checkpoint on the lab's existing everyday Portuguese split."""

import argparse
import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from agavus.corpus.anonymize import contains_personal_data
from agavus.model.agathe import AgatheModel
from agavus.model.bundle import digest
from agavus.model.depth_pilot import _write
from agavus.model.dialogues.everyday_teacher import SOURCE
from agavus.model.generation import greedy_answer
from agavus.model.lora import load_base
from agavus.model.sft import (
  Conversation,
  TuneConfig,
  TuneRun,
  load_conversations,
  masked_loss,
  prompt,
  tune,
)

SAMPLES = 12


def _everyday(path: Path, reserved: set[tuple[tuple[str, str], ...]]) -> list[Conversation]:
  """Select distinct provenance-bearing everyday rows with no held-out transcript overlap."""
  rows = []
  for row in load_conversations(path):
    if row.source != SOURCE or row.turns in reserved:
      continue
    if any(contains_personal_data(text) for _, text in row.turns):
      continue
    rows.append(row)
    reserved.add(row.turns)
  if not rows:
    raise ValueError(f"no eligible everyday dialogue in {path.name}")
  return rows


def _samples(model: AgatheModel, dev: list[Conversation]) -> list[dict[str, object]]:
  cases = []
  for row in dev[:: max(1, len(dev) // SAMPLES)][:SAMPLES]:
    question = row.turns[0][1]
    answer, looped = greedy_answer(model, prompt(question), 192)
    cases.append(
      {"origin_ref": row.origin_ref, "question": question, "answer": answer, "looped": looped}
    )
  return cases


@dataclass
class TrainingProgress:
  """Publish an optional atomic heartbeat alongside the training workspace."""

  path: Path | None
  out: Path
  seed: int = 0
  step: int = 0
  total: int = 0
  loss: float | None = None
  started: float = field(default_factory=perf_counter)
  last: float = 0.0

  def publish(self, stage: str) -> None:
    """Write only measured values, including a final state after checkpoint verification."""
    if self.path is None:
      return
    self.last = perf_counter()
    self.path.parent.mkdir(parents=True, exist_ok=True)
    _write(
      self.path,
      {
        "run": self.out.name,
        "stage": stage,
        "step": self.step,
        "total_steps": self.total,
        "seconds_per_step": (self.last - self.started) / self.step if self.step else None,
        "validation_loss": self.loss,
        "updated_at": datetime.now(UTC).isoformat(),
      },
    )

  def observe(self, counts: tuple[int, int]) -> None:
    """Write at most once per second, except for the final optimizer update."""
    self.step, self.total = counts
    if self.step == self.total or perf_counter() - self.last >= 1:
      self.publish("training")


def run(
  base: Path,
  tokenizer: Path,
  inputs: Path,
  device: str,
  live: TrainingProgress,
) -> None:
  """Use a disjoint dev set throughout and write the new weights to a separate directory."""
  out = live.out
  if out.exists():
    raise FileExistsError(out)
  live.publish("initializing")
  seen: set[tuple[tuple[str, str], ...]] = set()
  dev_file, train_file = inputs / "dev.jsonl", inputs / "train.jsonl"
  dev = _everyday(dev_file, seen)
  train = _everyday(train_file, seen)
  if {row.origin_ref for row in train} & {row.origin_ref for row in dev}:
    raise ValueError("training and development origins overlap")
  model = load_base(base, tokenizer, device)
  baseline = masked_loss(model, model.tokenizer, dev)
  before = _samples(model, dev)
  settings = TuneConfig(batch=12, check_every=200, log_every=40, seed=live.seed)
  began = perf_counter()
  live.started = began
  live.total = ceil(len(train) / settings.batch)
  live.loss = baseline
  live.publish("training")
  model, history = tune(model, train, settings, TuneRun(None, dev, live.observe))
  live.publish("evaluating")
  elapsed = perf_counter() - began
  validation = masked_loss(model, model.tokenizer, dev)
  profile = {
    "candidate": out.name,
    "parameters": model.size(),
    "config": asdict(model.config),
    "stage": "fluency",
    "base_weights_sha256": digest(base / "weights.pt"),
    "tokenizer_sha256": digest(tokenizer),
    "training_rows": len(train),
    "development_rows": len(dev),
    "train_sha256": digest(train_file),
    "dev_sha256": digest(dev_file),
    "settings": asdict(settings),
    "history": history,
    "training_seconds": elapsed,
    "baseline_dev_loss": baseline,
    "validation_loss": validation,
    "updated_at": datetime.now(UTC).isoformat(),
  }
  after = _samples(model, dev)
  out.parent.mkdir(parents=True, exist_ok=True)
  with TemporaryDirectory(dir=out.parent) as work:
    staged = Path(work) / "checkpoint"
    staged.mkdir()
    torch.save([w.detach().cpu() for w in model.parameters()], staged / "weights.pt")
    profile["weights_sha256"] = digest(staged / "weights.pt")
    _write(staged / "profile.json", profile)
    _write(staged / "development.json", {"before": before, "after": after})
    load_base(staged, tokenizer)
    staged.rename(out)
  live.loss = validation
  live.publish("complete")
  print(json.dumps(profile, ensure_ascii=False), flush=True)


def main() -> None:
  """Train only on the existing local everyday train/dev pair."""
  parser = argparse.ArgumentParser(description=__doc__)
  for key in ("base", "tokenizer", "inputs", "out"):
    parser.add_argument("--" + key, type=Path, required=True)
  parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
  parser.add_argument("--progress", type=Path)
  parser.add_argument("--seed", type=int, default=0)
  args = parser.parse_args()
  live = TrainingProgress(args.progress, args.out, args.seed)
  try:
    run(args.base, args.tokenizer, args.inputs, args.device, live)
  except (Exception, KeyboardInterrupt):
    live.publish("failed")
    raise


if __name__ == "__main__":
  main()
