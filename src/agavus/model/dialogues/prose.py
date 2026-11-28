"""Continue the 100M base on the documented Brazilian novel for the optional comparison."""

import argparse
import hashlib
import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import httpx

from agavus.config.settings import load_settings
from agavus.model.agathe import continue_training, placed
from agavus.model.agathe_run import save_run
from agavus.model.checkpoint import load_checkpoint
from agavus.model.data import Split
from agavus.model.federal import save_bytes
from agavus.model.tokenizer import TOKENIZER_FILE

EDITION = "https://www.gutenberg.org/ebooks/55752"
MIRROR = (
  "https://www.mirrorservice.org/sites/ftp.ibiblio.org/pub/docs/books/gutenberg/"
  "5/5/7/5/55752/55752-0.txt"
)
SHA256 = "edf63f2d588cc4400a2cfc85db4116b04dfce417451e41566c5d553e6cb04df9"


def novel(payload: bytes) -> str:
  if hashlib.sha256(payload).hexdigest() != SHA256:
    raise ValueError("Dom Casmurro source has changed")
  text = payload.decode("utf-8-sig")
  return text.split("***", 2)[2].partition("*** END OF")[0].strip()


def run_prose(arguments: Sequence[str]) -> int:
  data = load_settings().data_dir
  parser = argparse.ArgumentParser(prog="python -m agavus.model dialogue-prose")
  parser.add_argument("--run", type=Path, required=True)
  parser.add_argument("--bundle", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--steps", type=int, default=16)
  parser.add_argument("--batch", type=int, default=8)
  parser.add_argument("--bf16", action="store_true")
  opts = parser.parse_args(arguments)
  if opts.steps < 1 or opts.batch < 1:
    parser.error("steps and batch must be positive")
  source = data / "lab/text/prose/55752-0.txt"
  if not source.exists():
    response = httpx.get(MIRROR, timeout=45, follow_redirects=True)
    response.raise_for_status()
    novel(response.content)
    save_bytes(source, response.content)
  text = novel(source.read_bytes())
  base = load_checkpoint(opts.run, opts.bundle, data / TOKENIZER_FILE, data)
  config = replace(base.config, device=opts.device, rate=3e-5, bf16=opts.bf16, batch=opts.batch)
  model, _ = continue_training(placed(base, config), Split((text,), ()), steps=opts.steps)
  record = json.loads((opts.run / "run.json").read_bytes())
  record["continued_pretraining"] = {
    "source": EDITION,
    "mirror": MIRROR,
    "sha256": SHA256,
    "author": "Machado de Assis",
    "title": "Dom Casmurro",
    "license": "public domain",
    "steps": opts.steps,
    "rate": config.rate,
    "batch": config.batch,
  }
  save_run(opts.out, model, record)
  return 0
