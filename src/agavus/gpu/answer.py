"""Answer baseline prompts with Gemma 4 alone and with a trained adapter, batched by vLLM. Run on
the machine in its vLLM environment.

Self-contained like `sft.py`: no agavus imports, resumable (answers already written are kept),
greedy decoding. The base model loads once in bf16; `base` answers run without the LoRA adapter
and `agathe` answers with it, so both see the same weights and prompts. vLLM batches the set, so
256 answers take minutes instead of the 1.5 h one-at-a-time transformers generation took (used
up to v2.1; compare the two variants within one run, not across the switch). Like a training run,
the output folder gets `progress.json` (`step` of `total_steps`) and a `DONE` marker.

With `--samples N` only the adapter answers, N times per prompt at the chat's temperature, as
variants `s0`..`sN-1`, for preference pairs (`agavus.model.preference`). Every answer records
whether it stopped at the token limit (`cut`).

  python answer.py --model <weights dir> --adapter <adapter dir> --prompts <jsonl> --out <jsonl>
"""

import argparse
import importlib
import json
import os
from pathlib import Path

MAX_NEW_TOKENS = 700
# Named-search prompts reach about 6.1k tokens; the answer's 700 must fit after the longest one.
MAX_LEN = 7168  # vLLM fits at most ~8.1k on a 5090 beside the bf16 weights
CHUNK = 64  # prompts per vLLM call; answers and progress are saved after each
VARIANTS = ("base", "agathe")
TEMPERATURE = 0.7  # the chat's (agavus.server.gemma), so samples are what users would see
type Row = dict[str, object]


def split_thought(text: str) -> tuple[str, str]:
  """(thought, answer) of a Gemma 4 reply generated with thinking on and special tokens kept:
  `<|channel>thought\n...<channel|>answer`. A reply cut inside its thought has no answer."""
  opened, closed = "<|channel>", "<channel|>"
  if closed in text:
    thought, answer = text.split(closed, 1)
    return thought.replace(opened, "", 1).removeprefix("thought").strip(), answer.strip()
  if opened in text:
    return text.replace(opened, "", 1).removeprefix("thought").strip(), ""
  return "", text.strip()


def done_keys(out: Path) -> set[tuple[str, str]]:
  """(id, variant) pairs already answered in `out`."""
  if not out.exists():
    return set()
  rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line]
  return {(str(row["id"]), str(row["variant"])) for row in rows}


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--model", required=True)
  parser.add_argument("--adapter", required=True, type=Path)
  parser.add_argument("--prompts", required=True, type=Path)
  parser.add_argument("--out", required=True, type=Path)
  parser.add_argument("--samples", type=int, default=0, help=">0: sampled adapter answers only")
  parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
  parser.add_argument("--thinking", action="store_true", help="Gemma 4 thinks before answering")
  parser.add_argument("--adapter-only", action="store_true", help="skip Gemma 4 alone (probes)")
  args = parser.parse_args()
  rows: list[Row] = [json.loads(line) for line in args.prompts.read_text().splitlines() if line]
  done = done_keys(args.out)
  # vLLM exists only in the machine's vLLM environment, never on the Mac that type-checks this.
  vllm = importlib.import_module("vllm")
  lora = importlib.import_module("vllm.lora.request")
  rank = int(json.loads((args.adapter / "adapter_config.json").read_text())["r"])
  llm = vllm.LLM(
    model=args.model,
    dtype="bfloat16",
    enable_lora=True,
    max_lora_rank=rank,
    max_model_len=MAX_LEN,
    gpu_memory_utilization=0.97,
    seed=0,
  )
  adapter = lora.LoRARequest("agathe", 1, str(args.adapter))
  if args.samples > 0:
    names = [f"s{n}" for n in range(args.samples)]
    passes = [("agathe", names)]
    params = vllm.SamplingParams(
      n=args.samples,
      temperature=TEMPERATURE,
      seed=0,
      max_tokens=args.max_new_tokens,
      skip_special_tokens=not args.thinking,
    )
  else:
    passes = [
      (variant, [variant]) for variant in VARIANTS if variant == "agathe" or not args.adapter_only
    ]
    params = vllm.SamplingParams(
      temperature=0.0, max_tokens=args.max_new_tokens, skip_special_tokens=not args.thinking
    )
  # The thought markers are special tokens: kept with thinking on, so the thought can be split.
  template = {"enable_thinking": args.thinking}
  progress = args.out.parent / "progress.json"
  total = len(rows) * sum(len(names) for _, names in passes)
  finished = len(done)
  with args.out.open("a", encoding="utf-8") as out:
    for variant, names in passes:
      pending = [row for row in rows if (str(row["id"]), names[0]) not in done]
      for start in range(0, len(pending), CHUNK):
        chunk = pending[start : start + CHUNK]
        outputs = llm.chat(
          [row["messages"] for row in chunk],
          params,
          lora_request=adapter if variant == "agathe" else None,
          use_tqdm=False,
          chat_template_kwargs=template,
        )
        for row, output in zip(chunk, outputs, strict=True):
          for name, choice in zip(names, output.outputs, strict=True):
            thought, text = split_thought(str(choice.text))
            cut = choice.finish_reason == "length"
            answer = {"id": row["id"], "variant": name, "answer": text, "cut": cut}
            if args.thinking:
              answer["thought"] = thought
            out.write(json.dumps(answer) + "\n")
        out.flush()
        finished += len(chunk) * len(names)
        part = progress.with_suffix(".part")
        print(f"answered {finished} of {total} ({variant})", flush=True)
        part.write_text(json.dumps({"step": finished, "total_steps": total, "stage": "answer"}))
        os.replace(part, progress)
  (args.out.parent / "DONE").write_text("ok\n")


if __name__ == "__main__":
  main()
