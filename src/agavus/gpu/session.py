"""One end-to-end Agathe training session on GPU Brasil, safe to re-run (docs/gpu-session.md).

Every stage first checks whether its result already exists (a machine named `agavus-fluency`,
matching file hashes, a verified model, a DONE marker, a synced adapter) and skips the work
when it does, so a crashed or interrupted session resumes where it stopped.
"""

import json
import re
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from agavus.gpu import provider, remote
from agavus.gpu.box import Box, BoxError, box_at, sha256
from agavus.gpu.catalog import choose
from agavus.gpu.provider import Machine, ProviderError
from agavus.gpu.state import Tracker, training_from

NAME = "agavus-fluency"
SSH_KEY_NAME = "gpu-macmini"
DISK = "agavus-training"
POLL_SECONDS = 15
TRAIN_POLL_SECONDS = 5  # the live log and progress refresh while training
COST_EVERY = 60  # training polls between provider cost checks (about 5 min)
_ESCAPES = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")  # cursor moves from nested progress bars
_GONE = {"deleting", "deleted", "error", "failed"}
type Outcome = tuple[str, bool]  # (plain-language detail, skipped because already done)


class StageError(Exception):
  """A stage cannot continue; the message is shown to the owner as is."""


@dataclass(frozen=True)
class Plan:
  """What to train and what the owner allowed (renting and deleting need explicit flags)."""

  data: Path
  epochs: float = 1.0
  steps: int = 0
  max_price_brl: float = 12.0
  approve_create: bool = False
  delete_when_done: bool = False
  disk_timeout_minutes: float = 45.0
  continue_from: str = ""  # a finished run whose adapter this run starts from
  learning_rate: float = 1e-4

  def run_name(self, data_sha: str) -> str:
    """Same data, length and start = same run, so a re-run resumes instead of starting over."""
    length = f"s{self.steps}" if self.steps > 0 else f"e{self.epochs:g}"
    if self.continue_from:
      return f"{self.continue_from}-plus-{length}"
    return f"agathe-sft-{data_sha[:8]}-{length}"

  def flags(self) -> str:
    length = f"--steps {self.steps}" if self.steps > 0 else f"--epochs {self.epochs:g}"
    start = f" --init-adapter {remote.run_dir(self.continue_from)}/adapter" * bool(
      self.continue_from
    )
    return f"{length} --lr {self.learning_rate:g}{start}"


@dataclass
class Context:
  plan: Plan
  tracker: Tracker
  data_sha: str
  machine: Machine | None = None
  box: Box | None = None
  log_offset: int = 0  # bytes of the machine's train.log already shown
  sleep: Callable[[float], None] = field(default=time.sleep)

  def remote(self) -> Box:
    if self.box is None:
      raise StageError("not connected to the machine")
    return self.box


def _wait(ctx: Context, check: Callable[[], str | None], minutes: float, what: str) -> str:
  """Poll `check` until it returns a value; the tracker shows what is being waited for."""
  deadline = time.monotonic() + minutes * 60
  while time.monotonic() < deadline:
    found = check()
    if found is not None:
      return found
    ctx.sleep(POLL_SECONDS)
  raise StageError(f"gave up after {minutes:g} min waiting for {what}")


def _gpu(ctx: Context) -> Outcome:
  live = [item for item in provider.machines() if item.name == NAME and item.status not in _GONE]
  reused = bool(live)
  if not reused:
    choice = choose(provider.catalog(), ctx.plan.max_price_brl)
    if choice is None:
      raise StageError(f"no GPU from the list is available under R$ {ctx.plan.max_price_brl}/h")
    rent = f"{choice.label} ({choice.region}) at R$ {choice.price_per_hour_brl:.2f}/h"
    if not ctx.plan.approve_create:
      raise StageError(f"would rent {rent}; run again with --approve-create to allow it")
    ctx.tracker.note(f"Renting {rent}")
    provider.deploy(choice, NAME, SSH_KEY_NAME, DISK)

  def running() -> str | None:
    found = [item for item in provider.machines() if item.name == NAME]
    if found and found[0].status in _GONE:
      raise StageError(f"the machine failed while starting ({found[0].status})")
    if not found or found[0].status != "running":
      return None
    ctx.machine = provider.machine(found[0].instance_id)
    return ctx.machine.host or None

  _wait(ctx, running, 20, "the machine to start")
  machine = _machine(ctx)
  ctx.tracker.gpu = {
    "gpu_key": machine.gpu_key,
    "label": machine.label,
    "price_per_hour_brl": machine.price_per_hour_brl,
    "instance_status": machine.status,
  }
  return f"{'Reusing' if reused else 'Rented'} {machine.label}", reused


def _machine(ctx: Context) -> Machine:
  if ctx.machine is None:
    raise StageError("no machine is rented")
  return ctx.machine


def _connect(ctx: Context) -> Outcome:
  machine = _machine(ctx)
  ctx.box = box_at(machine.host, machine.port, machine.user)
  ctx.box.run("mkdir -p /workspace/local && touch /workspace/local/session.log")

  def disk() -> str | None:
    state = ctx.remote().run(f"cat {remote.DISK_STATE} 2>/dev/null || echo missing").strip()
    if state == "erro":
      raise StageError("the training disk reported an error (disco.estado = erro)")
    ctx.tracker.note(f"Training disk: {state}")
    return state if state == "pronto" else None

  _wait(ctx, disk, ctx.plan.disk_timeout_minutes, "the training disk")
  return "Connected; the training disk is ready", False


def _upload(ctx: Context) -> Outcome:
  box = ctx.remote()
  files = (
    (Path(__file__).with_name("sft.py"), f"{remote.WORK}/sft.py"),
    (ctx.plan.data, f"{remote.WORK}/data/train.jsonl"),
  )
  sent = [name for local, name in files if box.sha256(name) != sha256(local)]
  for local, name in files:
    if name in sent:
      box.push(local, name)
  return (
    (f"Uploaded {len(sent)} file(s)", False) if sent else ("Script and data already there", True)
  )


def _setup(ctx: Context) -> Outcome:
  box = ctx.remote()
  try:
    return f"Already installed ({box.run(remote.READY_CHECK).strip()})", True
  except BoxError:
    ctx.tracker.note("Installing PyTorch, TRL and PEFT (a few minutes)")
  box.run(remote.SETUP, timeout=1800)
  return f"Installed ({box.run(remote.READY_CHECK).strip()})", False


def _weights(ctx: Context) -> Outcome:
  box = ctx.remote()
  if box.run(remote.WEIGHTS_OK).strip() == remote.MODEL_SHA256:
    return "Gemma 4 already downloaded and verified", True
  ctx.tracker.note("Downloading 24 GB of Gemma 4 from Hugging Face")
  box.run(remote.WEIGHTS, timeout=7200)
  return f"Downloaded and verified (sha256 {remote.MODEL_SHA256[:12]}…)", False


def gpu_lines(text: str) -> list[str]:
  """Readable trainer log lines: progress bars, terminal codes and raw dicts are dropped."""
  plain = _ESCAPES.sub("", text).replace("\r", "\n")
  lines = (line.strip() for line in plain.split("\n"))
  return [line for line in lines if line and "%|" not in line and not line.startswith("{")]


def _poll_training(ctx: Context, run: str) -> str:
  """One SSH round trip: run status, progress and the new part of the machine's log."""
  out = ctx.remote().run(remote.train_status(run, ctx.log_offset)).split("\n", 3)
  status, body, size, text = [*out, "", "", "", ""][:4]
  if int(size.strip() or 0) < ctx.log_offset:
    ctx.log_offset = 0  # the log was replaced: read it again from the start
  complete = text[: text.rfind("\n") + 1]  # a half-written last line waits for the next poll
  ctx.log_offset += len(complete.encode("utf-8"))
  for line in gpu_lines(complete):
    ctx.tracker.say("gpu", line)
  progress = json.loads(body.strip() or "{}")
  if isinstance(progress, dict) and "step" in progress:
    ctx.tracker.training = training_from(progress)
    ctx.tracker.message = _training_message(ctx.tracker.training)
  ctx.tracker.save()
  return status.strip()


def _training_message(training: dict[str, object]) -> str:
  step, total, eta = training.get("step"), training.get("total_steps"), training.get("eta_seconds")
  left = f", about {round(eta / 60)} min left" if isinstance(eta, int | float) else ""
  return f"Training: step {step} of {total}{left}"


def _train(ctx: Context) -> Outcome:
  run = ctx.tracker.run
  status = _poll_training(ctx, run)
  if status == "done":
    return "Already trained (DONE marker found)", True
  if status == "stopped":
    if ctx.plan.continue_from:
      try:
        ctx.remote().run(remote.restore_adapter(ctx.plan.continue_from))
      except BoxError as error:
        raise StageError(f"the starting adapter {ctx.plan.continue_from} is missing") from error
    ctx.remote().run(remote.start_training(run, ctx.plan.flags()))
  polls = 0
  while (status := _poll_training(ctx, run)) != "done":
    if status == "stopped":
      tail = ctx.remote().run(remote.log_tail(run)).strip().replace("\n", " | ")
      raise StageError(f"training stopped without finishing; re-run to resume. Log: {tail}")
    polls += 1
    if polls % COST_EVERY == 0:
      _cost(ctx)
    ctx.sleep(TRAIN_POLL_SECONDS)
  return "Training finished", False


def _fetch(ctx: Context) -> Outcome:
  box, run = ctx.remote(), ctx.tracker.run
  source = box.run(remote.adapter_sha(f"{remote.run_dir(run)}/adapter")).strip()
  saved = box.run(remote.adapter_sha(f"{remote.DISK_RUNS}/{run}/adapter")).strip()
  if not source:
    raise StageError("the trained adapter is missing on the machine")
  if source != saved:
    box.run(remote.save_adapter(run), timeout=900)

  def synced() -> str | None:
    lines = box.run(remote.SYNCED).strip().splitlines()
    ctx.tracker.note("Waiting for the training disk to upload the adapter")
    return "synced" if lines == ["pronto"] else None

  _wait(ctx, synced, 30, "the training disk to finish uploading")
  return f"Adapter on the training disk (sha256 {source[:12]}…)", source == saved


def _cost(ctx: Context) -> None:
  if ctx.machine is None:
    return
  charged, hours = provider.usage(ctx.machine.instance_id)
  ctx.tracker.cost = {"charged_brl": charged, "hours": hours}
  ctx.tracker.save()


def _finish(ctx: Context) -> Outcome:
  _cost(ctx)
  machine = ctx.machine
  if machine is None:
    return "Nothing rented", True
  if not ctx.plan.delete_when_done:
    price = machine.price_per_hour_brl
    return f"Done. The machine is still running at R$ {price}/h; delete it when finished", False
  provider.delete(machine.instance_id)
  left = [item for item in provider.machines() if item.instance_id == machine.instance_id]
  suffix = " (deletion in progress)" if left else ""
  return f"Done. Machine deleted; the training disk keeps the adapter{suffix}", False


STEPS: tuple[tuple[str, str, Callable[[Context], Outcome]], ...] = (
  ("gpu", "Looking for a GPU", _gpu),
  ("connect", "Connecting", _connect),
  ("upload", "Checking the script and data on the machine", _upload),
  ("setup", "Checking the training software", _setup),
  ("weights", "Checking the Gemma 4 weights", _weights),
  ("train", "Starting training", _train),
  ("fetch", "Saving the adapter", _fetch),
  ("finish", "Finishing", _finish),
)
_EXPECTED = (ProviderError, BoxError, StageError, subprocess.TimeoutExpired, OSError, ValueError)


def run(plan: Plan, data_dir: Path) -> int:
  """Run every stage in order; stop at the first failure with a plain explanation."""
  data_sha = sha256(plan.data)
  tracker = Tracker(data_dir=data_dir, run=plan.run_name(data_sha))
  rows = sum(1 for line in plan.data.read_text(encoding="utf-8").splitlines() if line.strip())
  tracker.begin("preflight", "Checking the training data")
  tracker.finish("preflight", f"{rows:,} conversations, sha256 {data_sha[:12]}…")
  ctx = Context(plan=plan, tracker=tracker, data_sha=data_sha)
  for key, message, step in STEPS:
    tracker.begin(key, message)
    try:
      detail, skipped = step(ctx)
    except _EXPECTED as error:
      tracker.fail(key, str(error) or type(error).__name__)
      return 1
    tracker.finish(key, detail, skipped=skipped)
    if ctx.box is not None:
      ctx.box.log(f"=== stage {key}: {detail}")
  tracker.complete(tracker.message)
  return 0
