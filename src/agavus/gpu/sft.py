"""QLoRA SFT of conversational Agathe (Gemma 4 12B-it). Copied to and run on the rented machine.

Self-contained (no agavus imports), resumable and idempotent: a finished run (DONE marker)
exits at once; an interrupted run resumes from its newest checkpoint. Progress goes to
`<out>/progress.json` (atomic replace) at every log step for the session's dashboard.
4-bit loading needs CUDA; without a GPU the same code trains in bf16 (slowly), so the lab never
*requires* a GPU (AGENTS.md).

  python sft.py --model <weights dir> --data <chat jsonl> --out <run dir> [--steps 12]
"""

import argparse
import json
import os
import random
import shutil
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import (
  AutoTokenizer,
  BitsAndBytesConfig,
  PreTrainedTokenizerBase,
  TrainerCallback,
  TrainerControl,
  TrainerState,
  TrainingArguments,
)
from trl.trainer.sft_config import SFTConfig
from trl.trainer.sft_trainer import SFTTrainer

VALID_ROWS = 200  # seeded split shared with the MacBook trial: the first 200 rows validate
HISTORY = 400  # loss points kept for the dashboard chart
type Row = dict[str, object]


def write_json(path: Path, document: Row) -> None:
  """Atomic replace, so a reader never sees a half-written file."""
  part = path.with_suffix(".part")
  part.write_text(json.dumps(document), encoding="utf-8")
  os.replace(part, path)


def split(lines: list[str]) -> tuple[list[Row], list[Row]]:
  """(train, validation) chat rows: a fixed seed-0 shuffle, first VALID_ROWS validate."""
  rows: list[Row] = [{"messages": json.loads(line)["messages"]} for line in lines if line.strip()]
  random.Random(0).shuffle(rows)
  return rows[VALID_ROWS:], rows[:VALID_ROWS]


def now() -> str:
  return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def number(value: object) -> float | None:
  """A metric as a float; transformers 5 may hand callbacks numbers formatted as strings."""
  if isinstance(value, bool) or not isinstance(value, int | float | str):
    return None
  try:
    return float(value)
  except ValueError:
    return None


def readable(step: int, total: int, logs: dict[str, object]) -> str | None:
  """One plain log line for the live view, e.g. `step 120/940 · loss 1.234 · lr 9.0e-05`."""
  parts = []
  for key, label in (("loss", "loss"), ("eval_loss", "validation loss"), ("learning_rate", "lr")):
    value = number(logs.get(key))
    if value is not None:
      parts.append(f"{label} {value:.1e}" if key == "learning_rate" else f"{label} {value:.3f}")
  return " · ".join([f"step {step}/{total}", *parts]) if parts else None


class Progress(TrainerCallback):
  """Publish step, losses, learning rate, speed and ETA after every log line."""

  def __init__(self, path: Path, run: str) -> None:
    self.path, self.run = path, run
    self.history: list[Row] = []
    self.last: Row = {}
    self.started = time.monotonic()
    self.first_step: int | None = None

  def publish(self, state: TrainerState, stage: str) -> None:
    step, total = state.global_step, state.max_steps
    if self.first_step is None:
      self.first_step = step
    done = step - self.first_step
    per_step = (time.monotonic() - self.started) / done if done > 0 else None
    self.last.update(
      run=self.run,
      stage=stage,
      step=step,
      total_steps=total,
      epoch=state.epoch,
      seconds_per_step=per_step,
      eta_seconds=per_step * (total - step) if per_step is not None else None,
      history=self.history[-HISTORY:],
      updated_at=now(),
    )
    write_json(self.path, self.last)

  def on_train_begin(
    self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: object
  ) -> None:
    self.publish(state, "training")

  def on_log(
    self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: object
  ) -> None:
    logs = kwargs.get("logs")
    if isinstance(logs, dict):
      self.record(state.global_step, logs)
      line = readable(state.global_step, state.max_steps, logs)
      if line is not None:
        print(line, flush=True)
    self.publish(state, "training")

  def record(self, step: int, logs: dict[str, object]) -> None:
    """Keep the newest training and validation loss and append them to the chart history."""
    loss, validation = number(logs.get("loss")), number(logs.get("eval_loss"))
    if loss is not None:
      self.last.update(loss=loss, learning_rate=number(logs.get("learning_rate")))
      self.history.append({"step": step, "loss": loss, "validation_loss": None})
    if validation is not None:
      self.last["validation_loss"] = validation
      self.history.append({"step": step, "loss": None, "validation_loss": validation})


def options() -> argparse.Namespace:
  parser = argparse.ArgumentParser()
  parser.add_argument("--model", required=True)
  parser.add_argument("--data", required=True, type=Path)
  parser.add_argument("--out", required=True, type=Path)
  parser.add_argument("--epochs", type=float, default=1.0)
  parser.add_argument("--steps", type=int, default=0, help=">0 overrides epochs (smoke test)")
  parser.add_argument("--lr", type=float, default=1e-4)
  parser.add_argument("--rank", type=int, default=32)
  parser.add_argument("--seq", type=int, default=4096)  # v2 legal rows reach ~3.7k tokens
  parser.add_argument("--eval-every", type=int, default=100)
  parser.add_argument("--init-adapter", type=Path, help="continue from this LoRA adapter")
  return parser.parse_args()


def config(args: argparse.Namespace) -> SFTConfig:
  """Recipe H's settings: effective batch 8, cosine LR, loss on assistant replies only."""
  quantized = torch.cuda.is_available()
  load: dict[str, object] = {"dtype": torch.bfloat16}
  if quantized:
    load["quantization_config"] = BitsAndBytesConfig(
      load_in_4bit=True,
      bnb_4bit_quant_type="nf4",
      bnb_4bit_compute_dtype=torch.bfloat16,
      bnb_4bit_use_double_quant=True,
    )
  return SFTConfig(
    output_dir=str(args.out),
    num_train_epochs=args.epochs,
    max_steps=args.steps if args.steps > 0 else -1,
    learning_rate=args.lr,
    lr_scheduler_type="cosine",
    warmup_steps=10,
    per_device_train_batch_size=1,  # one 4k-token row fits where two 2k ones did
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=8,
    activation_checkpointing=True,
    bf16=True,
    max_length=args.seq,
    logging_steps=5,
    eval_strategy="steps",
    eval_steps=args.eval_every,
    eval_on_start=args.init_adapter is not None,  # the starting point's validation loss
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    save_steps=args.eval_every,
    save_total_limit=2,
    optim="adamw_8bit" if quantized else "adamw_torch",
    report_to="none",
    assistant_only_loss=True,
    remove_unused_columns=False,
    seed=0,
    model_init_kwargs=load,
  )


def start_from(model: object, adapter: Path) -> None:
  """Load a finished adapter's LoRA weights into the fresh one (same rank and targets)."""
  state = load_file(str(adapter / "adapter_model.safetensors"))
  result = set_peft_model_state_dict(model, state)
  unexpected = getattr(result, "unexpected_keys", [])
  if unexpected:
    raise ValueError(f"starting adapter does not match: {len(unexpected)} unexpected weights")
  print(f"STARTED_FROM {adapter}", flush=True)


def starting_loss(history: list[Row]) -> float | None:
  """Validation loss measured before the first step (eval_on_start), if any."""
  first = next((row for row in history if row.get("validation_loss") is not None), None)
  return number(first.get("validation_loss")) if first and first.get("step") == 0 else None


def save_best(
  trainer: SFTTrainer,
  tokenizer: PreTrainedTokenizerBase,
  args: argparse.Namespace,
  start: float | None,
  final: float | None,
) -> None:
  """Save the best checkpoint; keep the starting adapter when continuing did not beat it."""
  target = args.out / "adapter"
  if args.init_adapter is not None and start is not None and final is not None and final >= start:
    shutil.copytree(args.init_adapter, target, dirs_exist_ok=True)
    print(f"KEPT_STARTING_ADAPTER validation {final:.4f} >= {start:.4f}", flush=True)
    return
  trainer.save_model(str(target))
  tokenizer.save_pretrained(str(target))


def main() -> None:
  args = options()
  args.out.mkdir(parents=True, exist_ok=True)
  if (args.out / "DONE").exists():
    print("ALREADY_DONE", args.out)
    return
  train, valid = split(args.data.read_text(encoding="utf-8").splitlines())
  progress = Progress(args.out / "progress.json", args.out.name)
  tokenizer = AutoTokenizer.from_pretrained(args.model)
  lora = LoraConfig(
    r=args.rank,
    lora_alpha=args.rank,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules="all-linear",
  )
  trainer = SFTTrainer(
    model=args.model,
    args=config(args),
    train_dataset=Dataset.from_list(train),
    eval_dataset=Dataset.from_list(valid),
    peft_config=lora,
    processing_class=tokenizer,
    callbacks=[progress],
  )
  checkpoints = sorted(args.out.glob("checkpoint-*"), key=lambda path: int(path.name[11:]))
  if args.init_adapter is not None and not checkpoints:
    start_from(trainer.model, args.init_adapter)
  try:
    trainer.train(resume_from_checkpoint=str(checkpoints[-1]) if checkpoints else None)
    progress.publish(trainer.state, "evaluating")
    final = number(trainer.evaluate().get("eval_loss"))
    progress.last["validation_loss"] = final
    save_best(trainer, tokenizer, args, starting_loss(progress.history), final)
  except BaseException:
    progress.publish(trainer.state, "failed")
    raise
  progress.publish(trainer.state, "complete")
  (args.out / "DONE").write_text(json.dumps(progress.last), encoding="utf-8")
  print("ADAPTER_SAVED", args.out / "adapter")


if __name__ == "__main__":
  main()
