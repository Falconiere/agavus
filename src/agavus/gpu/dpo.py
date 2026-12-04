"""DPO of Agathe on top of a finished SFT adapter. Copied to and run on the rented machine.

The pairs come from `agavus.model.preference`: the adapter's own sampled answers, the best
clean one (or the approved reference) as `chosen` and the worst as `rejected`. The trainable
adapter starts from `--init-adapter` with sft.py's loader and LoRA settings, and a frozen copy
named `ref` gives the reference log-probabilities, so the KL anchor is the starting adapter,
not Gemma 4 alone (TRL uses an adapter named `ref` when present). Resumable like sft.py: a DONE
marker exits at once, an interrupted run resumes from its newest checkpoint.

  python dpo.py --model <weights dir> --data <pairs jsonl> --out <run dir> --init-adapter <dir>
"""

import argparse
import inspect
import json
from pathlib import Path
from typing import cast

from datasets import Dataset
from peft import LoraConfig, PeftModel
from transformers import AutoTokenizer
from trl.trainer import dpo_trainer
from trl.trainer.dpo_config import DPOConfig
from trl.trainer.dpo_trainer import DPOTrainer

from agavus.gpu.sft import (
  Progress,
  arguments,
  finished,
  lora,
  newest_checkpoint,
  shared,
  split,
  start_from,
  train_and_save,
)

BETA = 0.1  # TRL's default strength of the pull toward the reference
VALID_ROWS = 40
MAX_LENGTH = 4096  # prompt and answer; the pairs' prompts keep to about 3k tokens
KEYS = ("prompt", "chosen", "rejected")


def options() -> argparse.Namespace:
  parser = arguments(5e-6, 20)
  parser.add_argument("--init-adapter", required=True, type=Path)
  return parser.parse_args()


def config(args: argparse.Namespace) -> DPOConfig:
  return DPOConfig(
    **shared(args),
    beta=BETA,
    gradient_checkpointing=True,
    max_length=MAX_LENGTH,
    eval_on_start=True,  # the starting adapter's preference loss
  )


def with_reference(trainer: DPOTrainer, adapter: Path, settings: LoraConfig) -> PeftModel:
  """The trained PEFT model with `adapter` loaded twice: `default` trains, `ref` stays frozen."""
  peft = cast(PeftModel, trainer.accelerator.unwrap_model(trainer.model))
  if "ref" not in peft.peft_config:
    peft.add_adapter("ref", settings)
  start_from(peft, adapter, "ref")
  peft.set_adapter("default")
  for name, parameter in peft.named_parameters():
    if ".ref." in name:
      parameter.requires_grad_(False)
  return peft


def main() -> None:
  args = options()
  if finished(args.out):
    return
  if '"ref"' not in inspect.getsource(dpo_trainer):
    raise SystemExit("this TRL has no `ref` adapter support; the reference would be Gemma 4 alone")
  train, valid = split(args.data.read_text(encoding="utf-8").splitlines(), KEYS, VALID_ROWS)
  saved = json.loads((args.init_adapter / "adapter_config.json").read_text())
  settings = lora(int(saved["r"]), int(saved["lora_alpha"]), list(saved["target_modules"]))
  progress = Progress(args.out / "progress.json", args.out.name)
  pairs, held = Dataset.from_list(train), Dataset.from_list(valid)
  tokenizer = AutoTokenizer.from_pretrained(args.model)
  trainer = DPOTrainer(
    args.model,
    processing_class=tokenizer,
    peft_config=settings,
    args=config(args),
    train_dataset=pairs,
    eval_dataset=held,
    callbacks=[progress],
  )
  peft = with_reference(trainer, args.init_adapter, settings)
  if newest_checkpoint(args.out) is None:
    start_from(peft, args.init_adapter)
  print(f"{len(train)} pairs, {len(valid)} validate", flush=True)

  def save(final: float | None) -> None:
    peft.save_pretrained(str(args.out / "adapter"), selected_adapters=["default"])

  train_and_save(trainer, progress, args.out, save)


if __name__ == "__main__":
  main()
