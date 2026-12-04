"""Blend finished LoRA adapters into one, exactly: the weighted sum of their weight updates.

Each adapter adds `s * B @ A` to a layer (s = lora_alpha / r). Stacking `sqrt(w * s) * A` by rows
and `sqrt(w * s) * B` by columns gives one adapter of rank sum(r) whose update is
`sum(w * s * B @ A)`, with lora_alpha = rank so its own scale is 1. No base model is needed.
Copied to and run on the rented machine (the adapters never leave it), like `answer.py`.

  python merge_lora.py --adapter <dir>=0.5 --adapter <dir>=0.5 --out <dir>
"""

import argparse
import json
import math
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

WEIGHTS = "adapter_model.safetensors"
CONFIG = "adapter_config.json"


def blend(adapters: list[tuple[Path, float]], out: Path) -> None:
  """Write the blend of `adapters` (folder, weight) to `out`."""
  configs = [json.loads((folder / CONFIG).read_text()) for folder, _ in adapters]
  first = configs[0]
  for config in configs:
    if config.get("use_rslora") or config.get("use_dora"):
      raise ValueError("rsLoRA and DoRA adapters are not blended")
    if sorted(config["target_modules"]) != sorted(first["target_modules"]):
      raise ValueError("the adapters train different layers")
  states = [load_file(str(folder / WEIGHTS)) for folder, _ in adapters]
  if any(state.keys() != states[0].keys() for state in states):
    raise ValueError("the adapters hold different weights")
  merged: dict[str, torch.Tensor] = {}
  for key in states[0]:
    if ".lora_A." not in key and ".lora_B." not in key:
      raise ValueError(f"unexpected weight {key}")
    parts = []
    for state, config, (_, weight) in zip(states, configs, adapters, strict=True):
      factor = math.sqrt(weight * config["lora_alpha"] / config["r"])
      parts.append((state[key].float() * factor).to(state[key].dtype))
    merged[key] = torch.cat(parts, dim=0 if ".lora_A." in key else 1).contiguous()
  rank = sum(int(config["r"]) for config in configs)
  out.mkdir(parents=True, exist_ok=True)
  save_file(merged, str(out / WEIGHTS))
  (out / CONFIG).write_text(json.dumps({**first, "r": rank, "lora_alpha": rank}, indent=2))
  for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
    if (adapters[0][0] / name).is_file():
      shutil.copy(adapters[0][0] / name, out / name)


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--adapter", action="append", required=True, help="<folder>=<weight>")
  parser.add_argument("--out", required=True, type=Path)
  args = parser.parse_args()
  pairs = [item.rsplit("=", 1) for item in args.adapter]
  blend([(Path(folder), float(weight)) for folder, weight in pairs], args.out)
  print(f"BLENDED {args.out}", flush=True)


if __name__ == "__main__":
  main()
