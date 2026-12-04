"""`uv run python -m agavus.gpu train|score …` — run or resume one Agathe GPU session.

`score` answers the baseline test set with Gemma 4 alone and with a trained adapter.
"""

import argparse
import sys
from pathlib import Path
from typing import TypedDict

from agavus.config.settings import load_settings
from agavus.gpu import tmux
from agavus.gpu.session import Plan, blend_name, run, score

DATA = Path("phase1/data/sft_general_slice_clean.jsonl")
PROMPTS = Path("lab/eval/baseline-v1-prompts.jsonl")
ROOT = Path(__file__).resolve().parents[3]


def _parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(prog="python -m agavus.gpu", description=__doc__)
  commands = parser.add_subparsers(dest="command", required=True)
  train = commands.add_parser("train", help="rent, set up, train and save (re-run to resume)")
  train.add_argument("--data", type=Path, help="chat JSONL (default: the clean GigaVerbo slice)")
  train.add_argument("--epochs", type=float, default=1.0)
  train.add_argument("--continue-from", default="", help="start from this finished run's adapter")
  train.add_argument("--lr", type=float, default=1e-4, help="learning rate (5e-5 to continue)")
  train.add_argument(
    "--method", choices=("sft", "dpo"), default="sft", help="dpo: pairs on top of --continue-from"
  )
  train.add_argument("--steps", type=int, default=0, help=">0 trains this many steps (smoke)")
  train.add_argument("--seq", type=int, default=0, help="row length in tokens (0: 4,096)")
  train.add_argument("--max-price", type=float, default=12.0, help="R$ per hour ceiling")
  train.add_argument("--vip-only", action="store_true", help="rent only vip machines")
  train.add_argument(
    "--approve-create", action="store_true", help="allow renting a machine (billed hourly)"
  )
  train.add_argument(
    "--delete-when-done", action="store_true", help="delete the machine once the adapter is saved"
  )
  train.add_argument("--disk-timeout", type=float, default=45.0, help="minutes to wait for disk")
  train.add_argument(
    tmux.HERE, action="store_true", help="run in this terminal instead of the tmux session"
  )
  scoring = commands.add_parser("score", help="answer the baseline test set on a rented GPU")
  scoring.add_argument("--run", default="", help="finished run whose adapter answers")
  scoring.add_argument(
    "--blend",
    action="append",
    default=[],
    metavar="RUN=WEIGHT",
    help="answer with these finished runs' adapters merged (repeat; e.g. 0.5 each)",
  )
  scoring.add_argument("--prompts", type=Path, help=f"default: <data_dir>/{PROMPTS}")
  scoring.add_argument("--samples", type=int, default=0, help=">0: sampled adapter answers only")
  scoring.add_argument("--max-new-tokens", type=int, default=0, help="answer limit; 0: the chat's")
  scoring.add_argument("--thinking", action="store_true", help="think first (raise the limit)")
  scoring.add_argument("--adapter-only", action="store_true", help="no Gemma 4 alone (probes)")
  for option in ("--max-price", "--disk-timeout"):
    scoring.add_argument(option, type=float, default=12.0 if option == "--max-price" else 45.0)
  scoring.add_argument("--approve-create", action="store_true")
  scoring.add_argument("--vip-only", action="store_true")
  scoring.add_argument("--delete-when-done", action="store_true")
  scoring.add_argument(tmux.HERE, action="store_true")
  return parser


class _Renting(TypedDict):
  max_price_brl: float
  vip_only: bool
  approve_create: bool
  delete_when_done: bool
  disk_timeout_minutes: float


def _renting(args: argparse.Namespace) -> _Renting:
  """The rent and delete choices both commands share."""
  return _Renting(
    max_price_brl=args.max_price,
    vip_only=args.vip_only,
    approve_create=args.approve_create,
    delete_when_done=args.delete_when_done,
    disk_timeout_minutes=args.disk_timeout,
  )


def main(argv: list[str] | None = None) -> int:
  raw = sys.argv[1:] if argv is None else argv
  args = _parser().parse_args(raw)
  if not args.here:
    started = tmux.launch(raw, ROOT)
    if started >= 0:
      return started
  settings = load_settings()
  if args.command == "score":
    blend = tuple((run, float(weight)) for run, weight in (b.rsplit("=", 1) for b in args.blend))
    if not (args.run or blend):
      print("score needs --run or --blend", file=sys.stderr)
      return 2
    plan = Plan(
      data=args.prompts or settings.data_dir / PROMPTS,
      continue_from=args.run or blend_name(blend),
      blend=blend,
      samples=args.samples,
      answer_tokens=args.max_new_tokens,
      thinking=args.thinking,
      adapter_only=args.adapter_only,
      **_renting(args),
    )
    return score(plan, settings.data_dir)
  data: Path | None = args.data
  if data is None:
    if settings.fluency_dir is None:
      print("Set AGAVUS_FLUENCY_DIR or pass --data", file=sys.stderr)
      return 2
    data = settings.fluency_dir / DATA
  plan = Plan(
    data=data,
    epochs=args.epochs,
    steps=args.steps,
    continue_from=args.continue_from,
    learning_rate=args.lr,
    seq=args.seq,
    method=args.method,
    **_renting(args),
  )
  if plan.method == "dpo" and not plan.continue_from:
    print("--method dpo needs --continue-from <finished run>", file=sys.stderr)
    return 2
  code = run(plan, settings.data_dir)
  print(f"Progress: {settings.data_dir / 'lab/gpu-session/session.json'}")
  return code


if __name__ == "__main__":
  sys.exit(main())
