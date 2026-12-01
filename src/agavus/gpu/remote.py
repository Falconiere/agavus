"""Shell snippets run on the rented machine. Each is idempotent and checks before it works."""

ROOT = "/workspace/local"
WORK = f"{ROOT}/agathe"
VENV = f"{ROOT}/venv/bin/python"
MODEL_REPO = "google/gemma-4-12B-it"
MODEL_DIR = f"{ROOT}/models/gemma-4-12b-it-bf16"
# SHA-256 of model.safetensors, verified on 2026-12-01 (Hugging Face's own content hash).
MODEL_SHA256 = "5a84cb313260ac447237b890387116dfa8682e49a6b44bc585ae8353abbff18d"
DISK_STATE = "/workspace/disco.estado"
DISK_RUNS = "/workspace/disco/agavus/fluency-runs"

# The disk sync starves the network while big downloads run (RUNLOG 2026-11-30): pause it,
# always resume it.
_PAUSED = "pkill -STOP rclone || true; trap 'pkill -CONT rclone || true' EXIT; "
_UV = f'export PATH="$HOME/.local/bin:$PATH" UV_CACHE_DIR={ROOT}/uv-cache HF_HOME={ROOT}/hf; '

READY_CHECK = (
  f"{VENV} -c 'import torch, trl, peft, bitsandbytes; "
  "assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'"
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
  + f'{VENV} -c \'import torch; a = torch.randn(4096, 4096, device="cuda", '
  + 'dtype=torch.bfloat16); assert (a @ a).isfinite().all(); print("matmul ok")\''
)

WEIGHTS_OK = f"cat {MODEL_DIR}/.sha256 2>/dev/null || true"

WEIGHTS = (
  "set -e; "
  + _PAUSED
  + _UV
  + f"uvx --from huggingface_hub hf download {MODEL_REPO} --include '*.json' "
  + "--include '*.safetensors' --include '*.model' --include '*.jinja' --include 'tokenizer*' "
  + f"--local-dir {MODEL_DIR} > /dev/null; "
  + f"sum=$(sha256sum {MODEL_DIR}/model.safetensors | cut -d' ' -f1); "
  + f'test "$sum" = {MODEL_SHA256} || {{ echo "checksum mismatch: $sum"; exit 1; }}; '
  + f"echo $sum > {MODEL_DIR}/.sha256; echo $sum"
)


def run_dir(run: str) -> str:
  return f"{WORK}/runs/{run}"


def train_status(run: str) -> str:
  """'done', 'running' or 'stopped', plus the latest progress JSON on the next line."""
  folder = run_dir(run)
  return (
    f"if test -f {folder}/DONE; then echo done; "
    f"elif pgrep -f 'sft.py.*runs/{run}' >/dev/null; then echo running; else echo stopped; fi; "
    f"cat {folder}/progress.json 2>/dev/null || echo '{{}}'"
  )


def start_training(run: str, flags: str) -> str:
  folder = run_dir(run)
  return (
    f"mkdir -p {folder} && cd {WORK} && HF_HOME={ROOT}/hf nohup {VENV} sft.py "
    f"--model {MODEL_DIR} --data data/train.jsonl --out {folder} {flags} "
    f">> {folder}/train.log 2>&1 < /dev/null & echo started"
  )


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


SYNCED = (
  f"cat {DISK_STATE}; "
  "find /workspace/disco -type f -newer /workspace/disco.enviado 2>/dev/null | head -n 1"
)
