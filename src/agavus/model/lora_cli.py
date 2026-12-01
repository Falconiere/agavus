"""Standalone LoRA train and three-way comparison command."""

import argparse
import dataclasses
import hashlib
import json
import math
from collections.abc import Sequence
from pathlib import Path

from agavus.model.agathe import AgatheModel, placed
from agavus.model.bundle import digest
from agavus.model.checkpoint import load_checkpoint
from agavus.model.dialogues.journal import fingerprint
from agavus.model.law_search import Hit
from agavus.model.lora import (
  LoraConfig,
  LoraModel,
  PromotionEvidence,
  TuneOptions,
  load_adapter,
  load_base,
  promotion,
  save_adapter,
  tune_adapter,
)
from agavus.model.lora_eval import evaluate, report
from agavus.model.sft import Conversation, conversation_bytes, load_conversations


def _model(path: Path, tokenizer: Path, bundle: Path | None) -> AgatheModel:
  """Load either a raw pilot or the existing 100M run format."""
  return (
    load_base(path, tokenizer)
    if (path / "profile.json").is_file()
    else _old(path, bundle, tokenizer)
  )


def _old(path: Path, bundle: Path | None, tokenizer: Path) -> AgatheModel:
  """Require the matching bundle before accepting the legacy run artifact."""
  if bundle is None:
    raise ValueError("--bundle is required for a legacy 100M checkpoint")
  return load_checkpoint(path, bundle, tokenizer)


def reviewed_rows(path: Path, metadata: Path) -> list[Conversation]:
  """Bind the training file and each conversation to its passing Claude review."""
  manifest = json.loads(metadata.read_bytes())
  if manifest["train_sha256"] != digest(path):
    raise ValueError("training rows differ from the reviewed distillation report")
  if manifest.pop("run_id") != fingerprint(manifest):
    raise ValueError("modified distillation report")
  accepted = [r for r in manifest["rows"] if r["accepted"] is True]
  examples = load_conversations(path)
  if not examples:
    raise ValueError("empty reviewed training set")
  for row, example in zip(accepted, examples, strict=True):
    grade = row["review"]
    scores = (grade["adequacy"], grade["fluency"])
    approved = all(type(value) is int and value in (4, 5) for value in scores)
    if not (
      approved
      and grade["supported"] is True
      and row["judge_models"]
      and all(judge.startswith("claude-") for judge in row["judge_models"])
    ):
      raise ValueError("missing passing Claude review")
    if (
      example.source != "teacher:gemma-4"
      or example.source != row["source"]
      or example.origin_ref != row["origin_ref"]
      or example.license != row["license"]
      or example.turns != (("user", row["question"]), ("assistant", row["answer"]))
    ):
      raise ValueError("training example differs from its reviewed exchange")
  return examples


def _train(arguments: Sequence[str]) -> int:
  parser = argparse.ArgumentParser(prog="python -m agavus.model.lora train")
  parser.add_argument("--base", type=Path, required=True)
  parser.add_argument("--tokenizer", type=Path, required=True)
  parser.add_argument("--train", type=Path, required=True)
  parser.add_argument("--report", type=Path, required=True, help="reviewed distillation report")
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--steps", type=int, required=True)
  parser.add_argument("--rate", type=float, default=1e-4)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--progress-every", type=int, default=10)
  options = parser.parse_args(arguments)
  try:
    if options.progress_every < 1:
      raise ValueError("--progress-every must be positive")
    examples = reviewed_rows(options.train, options.report)
    adapter = LoraModel.new(load_base(options.base, options.tokenizer), LoraConfig())

    def observe(step: int, loss: float) -> None:
      if step in (1, options.steps) or step % options.progress_every == 0:
        print(f"lora: training {step}/{options.steps} loss {loss:.4f}", flush=True)

    history = tune_adapter(
      adapter,
      examples,
      options=TuneOptions(options.steps, options.rate, options.seed),
      observe=observe,
    )
    save_adapter(options.out, adapter, options.base, options.tokenizer)
  except (AttributeError, KeyError, OSError, TypeError, ValueError) as error:
    print(f"lora: {error}")
    return 1
  print(f"lora: saved rank-8 Q/V adapter at {options.out}; final loss {history[-1]:.4f}")
  return 0


def _routing(path: Path) -> bool:
  """Accept only completed reports with no failed or inconclusive dialogue."""
  report = json.loads(path.read_text(encoding="utf-8"))
  counts = report["contagens"]
  return bool(counts) and all(
    row["reprovados"] == row["inconclusivos"] == row["pendentes"] == 0 for row in counts.values()
  )


def _number(result: dict[str, object], key: str) -> float:
  """Read one finite numeric comparison metric from a generated report."""
  value = result[key]
  if isinstance(value, bool) or not isinstance(value, int | float):
    raise ValueError(f"comparison {key} is invalid")
  if not math.isfinite(value):
    raise ValueError(f"comparison {key} is nonfinite")
  return float(value)


def _compare(arguments: Sequence[str]) -> int:
  parser = argparse.ArgumentParser(prog="python -m agavus.model.lora compare")
  parser.add_argument("--hundred", type=Path, required=True)
  parser.add_argument("--base", type=Path, required=True)
  parser.add_argument("--adapter", type=Path, required=True)
  parser.add_argument("--tokenizer", type=Path, required=True)
  parser.add_argument("--eval", type=Path, required=True)
  sources = parser.add_mutually_exclusive_group(required=True)
  sources.add_argument("--search", type=Path)
  sources.add_argument("--hits", type=Path, help="frozen public retrieval by origin reference")
  parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--bundle", type=Path)
  parser.add_argument("--max-tokens", type=int, default=256)
  parser.add_argument("--limit", type=int, default=24)
  parser.add_argument("--routing", type=Path, help="adapter independent dialogues report")
  parser.add_argument("--fluency", type=Path, help="three-way independent fluency JSON")
  parser.add_argument("--promote", action="store_true")
  options = parser.parse_args(arguments)
  try:
    all_rows = load_conversations(options.eval)
    rows = all_rows[: options.limit]
    if options.limit < 1 or not rows:
      raise ValueError("--limit must select at least one frozen development row")
    frozen: Path | dict[str, list[Hit]] = options.search
    if options.hits:
      frozen = {
        ref: [Hit(**hit) for hit in found]
        for ref, found in json.loads(options.hits.read_bytes()).items()
      }
    results = {}
    for name in ("100m", "base", "adapter"):
      model: AgatheModel | LoraModel
      if name == "100m":
        original = _model(options.hundred, options.tokenizer, options.bundle)
        model = (
          original
          if options.device == "cpu"
          else placed(original, dataclasses.replace(original.config, device=options.device))
        )
        del original
      elif name == "base":
        model = load_base(options.base, options.tokenizer, options.device)
      else:
        model = load_adapter(options.adapter, options.base, options.tokenizer, options.device)
      print(f"Evaluating {name} on {len(rows)} frozen questions", flush=True)
      results[name] = report(evaluate(model, rows, frozen, options.max_tokens))
      del model
    fluency = json.loads(options.fluency.read_text()) if options.fluency else {}
    routing = _routing(options.routing) if options.routing else False
    evidence = PromotionEvidence(
      fluency=fluency,
      task={name: _number(result, "task") for name, result in results.items()},
      routing_held=routing,
      citation_held=_number(results["adapter"], "citation_rate")
      >= max(_number(results[n], "citation_rate") for n in ("base", "100m")),
      privacy_clean=all(bool(result["privacy_clean"]) for result in results.values()),
      unsupported_answers=int(_number(results["adapter"], "unsupported")),
      memorization_passed=False,
      release_set_clean=False,
    )
    decision = promotion(evidence)
    result = {
      "frozen_eval": str(options.eval),
      "subset_sha256": hashlib.sha256(conversation_bytes(rows)).hexdigest(),
      "row_ids": [row.origin_ref for row in rows],
      "evidence_sha256": digest(options.hits or options.search),
      "results": results,
      "promotion": dataclasses.asdict(decision),
    }
    options.out.write_text(
      json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
  except (OSError, TypeError, ValueError, KeyError) as error:
    print(f"lora: {error}")
    return 1
  promoted = decision.promoted if options.promote else False
  print(f"lora: compared frozen dev set → {options.out}; promoted={promoted}")
  return 0


def main(arguments: Sequence[str] | None = None) -> int:
  """Dispatch a standalone train or comparison workflow without the broad lab CLI."""
  parser = argparse.ArgumentParser(prog="python -m agavus.model.lora")
  parser.add_argument("action", choices=("train", "compare"))
  parsed, rest = parser.parse_known_args(arguments)
  return _train(rest) if parsed.action == "train" else _compare(rest)
