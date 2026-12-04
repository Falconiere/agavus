"""Shell snippets run on the rented machine. Each is idempotent and checks before it works."""

from collections.abc import Sequence

ROOT = "/workspace/local"
WORK = f"{ROOT}/agathe"
VENV = f"{ROOT}/venv/bin/python"
VLLM = f"{ROOT}/vllm-venv/bin/python"  # scoring and the teacher; its torch differs from training's
MODEL_REPO = "google/gemma-4-12B-it"
MODEL_DIR = f"{ROOT}/models/gemma-4-12b-it-bf16"
# SHA-256 of model.safetensors, verified on 2026-12-01 (Hugging Face's own content hash).
MODEL_SHA256 = "5a84cb313260ac447237b890387116dfa8682e49a6b44bc585ae8353abbff18d"
DISK_STATE = "/workspace/disco.estado"
DISK = "/workspace/disco"
DISK_RUNS = f"{DISK}/agavus/fluency-runs"
# The provider copies the whole disk (tens of GB) before it reports 'pronto'; from Oslo that
# ran at 7 MB/s with checksum failures (2026-12-03). A session needs one adapter, so it moves
# exactly that, straight to and from the disk's bucket with the rclone remote and credentials
# the provider installs on the machine (never printed), and verifies it with `rclone check`.
_BUCKET = '. /etc/gpubr-disk.env 2>/dev/null && test -n "$DISK_BUCKET"'
DISK_REACHABLE = f"{_BUCKET} && command -v rclone >/dev/null && echo yes || echo no"

# The disk sync starves the network while big downloads run (RUNLOG 2026-11-30): pause it,
# always resume it.
_PAUSED = "pkill -STOP rclone || true; trap 'pkill -CONT rclone || true' EXIT; "
_UV = f'export PATH="$HOME/.local/bin:$PATH" UV_CACHE_DIR={ROOT}/uv-cache HF_HOME={ROOT}/hf; '

READY_CHECK = (
  f"{VENV} -c 'import torch, trl, peft, bitsandbytes; "
  "assert torch.cuda.is_available(); print(torch.cuda.get_device_name())' && "
  f"{VLLM} -c 'import vllm' 2>/dev/null"
)

SETUP = (
  "set -e; "
  + _PAUSED
  + "command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh; "
  + _UV
  + f"uv venv -q --allow-existing -p 3.12 {ROOT}/venv; "
  + f"uv pip install -q -p {VENV} --index-url https://download.pytorch.org/whl/cu128 "
  + "--extra-index-url https://pypi.org/simple 'torch>=2.7'; "
  + f"uv pip install -q -p {VENV} transformers trl peft bitsandbytes accelerate datasets; "
  + f"uv venv -q --allow-existing -p 3.12 {ROOT}/vllm-venv; "
  + f"uv pip install -q -p {VLLM} vllm; "
  + f'{VENV} -c \'import torch; a = torch.randn(4096, 4096, device="cuda", '
  + 'dtype=torch.bfloat16); assert (a @ a).isfinite().all(); print("matmul ok")\''
)

WEIGHTS_OK = f"cat {MODEL_DIR}/.sha256 2>/dev/null || true"

MODEL_URL = f"https://huggingface.co/{MODEL_REPO}/resolve/main/model.safetensors"
WEIGHTS = (
  "set -e; "
  + _PAUSED
  + _UV
  + f"uvx --from huggingface_hub hf download {MODEL_REPO} --include '*.json' --include '*.model' "
  + f"--include '*.jinja' --include 'tokenizer*' --local-dir {MODEL_DIR} > /dev/null; "
  # The 24 GB file over one stream stalled at 11 GB from Slovakia, and hf_xet reached 5.6 MB/s;
  # 16 ranged connections took 6 minutes (2026-12-04). In Oslo the last GB crawled at 0.3 MB/s on
  # a few connections until restarted, so a connection under 512 KB/s is closed and retried.
  + "command -v aria2c >/dev/null || (apt-get update -qq && apt-get install -y -qq aria2); "
  + "aria2c -q -x 16 -s 16 -k 32M -c --file-allocation=none "
  + "--lowest-speed-limit=512K --max-tries=50 --retry-wait=2 "
  + f"-d {MODEL_DIR} -o model.safetensors {MODEL_URL}; "
  + f"sum=$(sha256sum {MODEL_DIR}/model.safetensors | cut -d' ' -f1); "
  + f'test "$sum" = {MODEL_SHA256} || {{ echo "checksum mismatch: $sum"; exit 1; }}; '
  + f"echo $sum > {MODEL_DIR}/.sha256; echo $sum"
)


def run_dir(run: str) -> str:
  return f"{WORK}/runs/{run}"


def session_name(run: str) -> str:
  """The tmux session that trains `run` on the machine (tmux rejects '.' and ':')."""
  return "agathe-" + run.replace(".", "_").replace(":", "_")


def train_status(run: str, offset: int) -> str:
  """Line 1: 'done', 'running' or 'stopped'. Line 2: progress JSON. Line 3: train.log size.
  Then the log text after byte `offset` (from the start if the log was replaced), at most 64 KB.
  """
  folder = run_dir(run)
  return (
    f"if test -f {folder}/DONE; then echo done; "
    f"elif tmux has-session -t ={session_name(run)} 2>/dev/null; then echo running; "
    "else echo stopped; fi; "
    f"tr -d '\\n' < {folder}/progress.json 2>/dev/null || printf '{{}}'; echo; "
    f"size=$(stat -c %s {folder}/train.log 2>/dev/null || echo 0); echo $size; "
    f"start={offset + 1}; test $size -lt {offset} && start=1; "
    f"tail -c +$start {folder}/train.log 2>/dev/null | head -c 65536"
  )


def adapter_path(run: str) -> str:
  """A run's adapter folder relative to the disk's root (the same path in its bucket)."""
  return f"{DISK_RUNS.removeprefix(DISK + '/')}/{run}/adapter"


def _transfer(source: str, target: str) -> str:
  # The provider's own full copy is paused meanwhile, and always resumed.
  return (
    f"set -e; {_BUCKET}; pkill -STOP -x rclone || true; trap 'pkill -CONT -x rclone || true' EXIT; "
    f"rclone copy {source} {target} --checksum --transfers 8; "
    f"rclone check {source} {target} --one-way"
  )


def disk_pull(relative: str) -> str:
  """Copy one folder from the disk's bucket to the machine's disk mount, checksum-verified."""
  return _transfer(f'"DISCO:$DISK_BUCKET/{relative}"', f"{DISK}/{relative}")


def disk_push(relative: str) -> str:
  """Copy one folder from the machine's disk mount to the disk's bucket, checksum-verified."""
  return _transfer(f"{DISK}/{relative}", f'"DISCO:$DISK_BUCKET/{relative}"')


def restore_adapter(run: str) -> str:
  """Copy a finished run's adapter back from the training disk when the machine lacks it."""
  local, saved = f"{run_dir(run)}/adapter", f"{DISK_RUNS}/{run}/adapter"
  return (
    f"test -f {local}/adapter_model.safetensors || "
    f"{{ test -f {saved}/adapter_model.safetensors && mkdir -p {run_dir(run)} && "
    f"cp -r {saved} {local}; }}"
  )


def start_training(run: str, flags: str, script: str = "sft.py") -> str:
  """Train inside a tmux session, so it keeps going when SSH drops; attach to watch it."""
  folder = run_dir(run)
  train = (
    f"cd {WORK} && HF_HOME={ROOT}/hf {VENV} {script} --model {MODEL_DIR} "
    f"--data data/train.jsonl --out {folder} {flags} >> {folder}/train.log 2>&1"
  )
  return (
    "command -v tmux >/dev/null || (apt-get update -qq && apt-get install -y -qq tmux); "
    f"mkdir -p {folder} && tmux new-session -d -s {session_name(run)} '{train}' && echo started"
  )


def start_answers(
  run: str, adapter_run: str, samples: int = 0, tokens: int = 0, thinking: bool = False
) -> str:
  """Answer the baseline prompts in a tmux session, written like a training run's folder."""
  folder = run_dir(run)
  answer = (
    f"cd {WORK} && HF_HOME={ROOT}/hf {VLLM} answer.py --model {MODEL_DIR} "
    f"--adapter {run_dir(adapter_run)}/adapter --prompts data/baseline-prompts.jsonl "
    f"--out {folder}/answers.jsonl{f' --samples {samples}' * bool(samples)}"
    f"{f' --max-new-tokens {tokens}' * bool(tokens)}{' --thinking' * thinking} "
    f">> {folder}/train.log 2>&1"
  )
  return (
    "command -v tmux >/dev/null || (apt-get update -qq && apt-get install -y -qq tmux); "
    f"mkdir -p {folder} && tmux new-session -d -s {session_name(run)} '{answer}' && echo started"
  )


SCORING = ("answer.py", "merge_lora.py")  # scripts the scoring stage sends to the machine


def blend_adapters(run: str, parents: Sequence[tuple[str, float]]) -> str:
  """Merge finished runs' adapters, weighted, into `run`'s adapter folder (merge_lora.py)."""
  sources = " ".join(f"--adapter {run_dir(name)}/adapter={weight:g}" for name, weight in parents)
  return f"cd {WORK} && {VLLM} merge_lora.py {sources} --out {run_dir(run)}/adapter"


def log_tail(run: str) -> str:
  return f"tr '\\r' '\\n' < {run_dir(run)}/train.log | grep -v '%|' | tail -n 3"


def adapter_sha(path: str) -> str:
  return f"sha256sum {path}/adapter_model.safetensors 2>/dev/null | cut -d' ' -f1"


def save_adapter(run: str) -> str:
  """Copy beside the target, then rename: the disk sync may upload half-written files."""
  source, target = f"{run_dir(run)}/adapter", f"{DISK_RUNS}/{run}/adapter"
  return (
    f"set -e; mkdir -p {DISK_RUNS}/{run}; rm -rf {target}.part; cp -r {source} {target}.part; "
    f"rm -rf {target}; mv {target}.part {target}; cp {run_dir(run)}/DONE {DISK_RUNS}/{run}/"
  )
