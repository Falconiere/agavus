"""Answer baseline prompts with Gemma 4 alone and with a trained adapter. Run on the machine.

Self-contained like `sft.py`: no agavus imports, resumable (answers already written are kept),
greedy decoding so a rerun gives the same text. The base model loads once in bf16; the adapter
is switched off for the `base` answers and on for the `agathe` ones, so both see the same
weights and the same prompts. Like a training run, the output folder gets `progress.json`
(`step` of `total_steps`) and a `DONE` marker, so the session follows it the same way.

  python answer.py --model <weights dir> --adapter <adapter dir> --prompts <jsonl> --out <jsonl>
"""

import argparse
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import cast

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

BATCH = 1  # bf16 Gemma 4 takes ~25 GB of 31; four ~4k-token prompts ran out of memory
MAX_NEW_TOKENS = 700
VARIANTS = ("base", "agathe")
type Row = dict[str, object]


def done_keys(out: Path) -> set[tuple[str, str]]:
  """(id, variant) pairs already answered in `out`."""
  if not out.exists():
    return set()
  rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line]
  return {(str(row["id"]), str(row["variant"])) for row in rows}


def chat_text(tokenizer: PreTrainedTokenizerBase, messages: list[dict[str, str]]) -> str:
  """The prompt exactly as training rendered conversations, ready for the answer."""
  text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
  return str(text)


def answer_batch(
  model: PeftModel, tokenizer: PreTrainedTokenizerBase, texts: list[str], variant: str
) -> list[str]:
  """Greedy answers for one batch; the adapter is off for the base variant."""
  batch = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
  generate = cast(Callable[..., torch.Tensor], model.generate)  # peft leaves it untyped
  with torch.no_grad():
    if variant == "base":
      with model.disable_adapter():
        output = generate(**batch, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    else:
      output = generate(**batch, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
  start = batch["input_ids"].shape[1]
  return [tokenizer.decode(row[start:], skip_special_tokens=True).strip() for row in output]


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--model", required=True)
  parser.add_argument("--adapter", required=True)
  parser.add_argument("--prompts", required=True, type=Path)
  parser.add_argument("--out", required=True, type=Path)
  args = parser.parse_args()
  rows: list[Row] = [json.loads(line) for line in args.prompts.read_text().splitlines() if line]
  done = done_keys(args.out)
  tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
  base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")
  model = PeftModel.from_pretrained(base, args.adapter).eval()
  progress = args.out.parent / "progress.json"
  finished, total = len(done), len(rows) * len(VARIANTS)
  with args.out.open("a", encoding="utf-8") as out:
    for variant in VARIANTS:
      pending = [row for row in rows if (str(row["id"]), variant) not in done]
      for start in range(0, len(pending), BATCH):
        chunk = pending[start : start + BATCH]
        texts = [chat_text(tokenizer, cast(list[dict[str, str]], row["messages"])) for row in chunk]
        for row, text in zip(chunk, answer_batch(model, tokenizer, texts, variant), strict=True):
          out.write(json.dumps({"id": row["id"], "variant": variant, "answer": text}) + "\n")
          out.flush()
        finished += len(chunk)
        part = progress.with_suffix(".part")
        print(f"answered {finished} of {total} ({variant})", flush=True)
        part.write_text(json.dumps({"step": finished, "total_steps": total, "stage": "answer"}))
        os.replace(part, progress)
  (args.out.parent / "DONE").write_text("ok\n")


if __name__ == "__main__":
  main()
