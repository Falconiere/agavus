"""One end-to-end Agathe training session on GPU Brasil, safe to re-run (docs/gpu-session.md).

Every stage first checks whether its result already exists (a machine named `agavus-fluency`,
matching file hashes, a verified model, a DONE marker, a synced adapter) and skips the work
when it does, so a crashed or interrupted session resumes where it stopped.
"""

import json
import re
import subprocess
import time
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path

from agavus.gpu import provider, remote
from agavus.gpu.box import Box, BoxError, box_at, sha256
from agavus.gpu.catalog import choose
from agavus.gpu.provider import Machine, ProviderError
from agavus.gpu.state import Tracker, training_from

NAME = "agavus-fluency"
GPU = Path(__file__).parent
# (local, on the machine under WORK): dpo.py imports `agavus.gpu.sft`, so that module travels
# with its two docstring-only package files.
SCRIPTS = (
  (GPU / "sft.py", "sft.py"),
  (GPU / "dpo.py", "dpo.py"),
  (GPU / "sft.py", "agavus/gpu/sft.py"),
  (GPU / "__init__.py", "agavus/gpu/__init__.py"),
  (GPU.parent / "__init__.py", "agavus/__init__.py"),
)
SSH_KEY_NAME = "gpu-macmini"
DISK = "agavus-training"
# Never train in these countries (owner, 2026-12-02): machines labeled "North America" were in
# China, copied the disk at about 1 MB/s and could not reach Hugging Face.
BANNED_COUNTRIES = frozenset({"CN"})
POLL_SECONDS = 15
TRAIN_POLL_SECONDS = 5  # the live log and progress refresh while training
COST_EVERY = 60  # training polls between provider cost checks (about 5 min)
SSH_RETRIES = 6  # dropped polls in a row (about 3 min) before following gives up
RETRY_SECONDS = 30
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
  vip_only: bool = False  # rent only vip machines (catalog.choose)
  approve_create: bool = False
  delete_when_done: bool = False
  disk_timeout_minutes: float = 45.0
  continue_from: str = ""  # a finished run whose adapter this run starts from
  learning_rate: float = 1e-4
  seq: int = 0  # training row length in tokens; 0 keeps sft.py's 4,096 (v2.6 thinking rows: 8,192)
  method: str = "sft"  # or "dpo": preference pairs on top of `continue_from` (dpo.py)
  samples: int = 0  # scoring: >0 samples the adapter that many times per prompt instead
  answer_tokens: int = 0  # scoring: answer length limit; 0 keeps answer.py's (the chat's)
  blend: tuple[tuple[str, float], ...] = ()  # scoring: finished runs merged as `continue_from`
  thinking: bool = False  # scoring: Gemma 4 thinks first; the judges see only the answer
  adapter_only: bool = False  # scoring: no Gemma 4 alone (memorization probes)

  def answer_flags(self) -> str:
    """answer.py's switches for this scoring plan."""
    return " --thinking" * self.thinking + " --adapter-only" * self.adapter_only

  def run_name(self, data_sha: str) -> str:
    """Same data, length and start = same run, so a re-run resumes instead of starting over."""
    length = f"s{self.steps}" if self.steps > 0 else f"e{self.epochs:g}"
    if self.method == "dpo":
      return f"{self.continue_from}-dpo-{data_sha[:8]}-{length}"
    if self.continue_from:
      return f"{self.continue_from}-plus-{data_sha[:8]}-{length}"
    return f"agathe-sft-{data_sha[:8]}-{length}"

  def flags(self) -> str:
    length = f"--steps {self.steps}" if self.steps > 0 else f"--epochs {self.epochs:g}"
    start = f" --init-adapter {remote.run_dir(self.continue_from)}/adapter" * bool(
      self.continue_from
    )
    return f"{length} --lr {self.learning_rate:g}{start}" + f" --seq {self.seq}" * bool(self.seq)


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
    choice = choose(provider.catalog(), ctx.plan.max_price_brl, ctx.plan.vip_only)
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


def location(raw: str) -> tuple[str, str]:
  """(country code, readable place) from an ipinfo.io reply; unknown when it is unreadable."""
  try:
    info = json.loads(raw)
  except ValueError:
    return "?", "unknown location"
  if not isinstance(info, dict):
    return "?", "unknown location"
  country = str(info.get("country") or "?")
  return country, ", ".join(str(info[k]) for k in ("city", "country", "org") if info.get(k))


def _connect(ctx: Context) -> Outcome:
  machine = _machine(ctx)
  ctx.box = box_at(machine.host, machine.port, machine.user)
  ctx.box.run("mkdir -p /workspace/local && touch /workspace/local/session.log")
  country, place = location(ctx.box.run("curl -s --max-time 10 https://ipinfo.io/json || true"))
  ctx.tracker.note(f"Machine is in {place}")
  if country in BANNED_COUNTRIES:
    provider.delete(machine.instance_id)  # the owner banned these places (2026-12-02)
    raise StageError(f"the machine is in {place}, a banned location; it was deleted")

  def disk() -> str | None:
    state = ctx.remote().run(f"cat {remote.DISK_STATE} 2>/dev/null || echo missing").strip()
    if state == "erro":
      raise StageError("the training disk reported an error (disco.estado = erro)")
    # The session moves only what it needs (remote.disk_pull/push), so a reachable bucket is
    # enough; the provider's full copy goes on in the background.
    reachable = ctx.remote().run(remote.DISK_REACHABLE).strip() == "yes"
    ctx.tracker.note(f"Training disk: {state}{', reachable' if reachable else ''}")
    return state if state == "pronto" or reachable else None

  _wait(ctx, disk, ctx.plan.disk_timeout_minutes, "the training disk")
  return "Connected; the training disk is reachable", False


def _send(ctx: Context, files: tuple[tuple[Path, str], ...]) -> Outcome:
  """Push each local file whose copy on the machine differs (by SHA-256)."""
  box = ctx.remote()
  sent = [name for local, name in files if box.sha256(name) != sha256(local)]
  for local, name in files:
    if name in sent:
      box.push(local, name)
  return (f"Uploaded {len(sent)} file(s)", False) if sent else ("Already on the machine", True)


def _upload(ctx: Context) -> Outcome:
  scripts = tuple((local, f"{remote.WORK}/{name}") for local, name in SCRIPTS)
  return _send(ctx, (*scripts, (ctx.plan.data, f"{remote.WORK}/data/train.jsonl")))


def _lines(path: Path) -> int:
  return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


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
  if training.get("stage") == "answer":  # a scoring run (answer.py), not training
    return f"Answering test questions: {step} of {total}{left}"
  return f"Training: step {step} of {total}{left}"


def _poll_patiently(ctx: Context, run: str) -> str:
  """`_poll_training` riding out short SSH drops: the job runs in tmux on the machine anyway."""
  for _ in range(SSH_RETRIES - 1):
    try:
      return _poll_training(ctx, run)
    except BoxError as error:
      ctx.tracker.note(f"Lost the connection for a moment, retrying ({error})")
      ctx.sleep(RETRY_SECONDS)
  return _poll_training(ctx, run)


def _restore(ctx: Context, run: str) -> None:
  """Put `run`'s adapter on the machine, pulling only that folder from the disk's bucket."""
  box = ctx.remote()
  if box.run(remote.adapter_sha(f"{remote.run_dir(run)}/adapter")).strip():
    return
  try:
    ctx.tracker.note(f"Fetching the adapter of {run} from the training disk")
    box.run(remote.disk_pull(remote.adapter_path(run)), timeout=1800)
    box.run(remote.restore_adapter(run))
  except BoxError as error:
    raise StageError(f"the adapter {run} is missing or failed its checksum") from error


def _follow(ctx: Context, start: Callable[[], None], what: str) -> Outcome:
  """Start the run's job unless it is done or running, then follow it to its DONE marker."""
  run = ctx.tracker.run
  status = _poll_training(ctx, run)
  if status == "done":
    return f"Already {what} (DONE marker found)", True
  if status == "stopped":
    if ctx.plan.continue_from:
      _restore(ctx, ctx.plan.continue_from)
    start()
  polls = 0
  while (status := _poll_patiently(ctx, run)) != "done":
    if status == "stopped":
      tail = ctx.remote().run(remote.log_tail(run)).strip().replace("\n", " | ")
      raise StageError(f"the job stopped without finishing; re-run to resume. Log: {tail}")
    polls += 1
    if polls % COST_EVERY == 0:
      _cost(ctx)
    ctx.sleep(TRAIN_POLL_SECONDS)
  return f"{what.capitalize()}", False


def _train(ctx: Context) -> Outcome:
  def start() -> None:
    script = f"{ctx.plan.method}.py"
    ctx.remote().run(remote.start_training(ctx.tracker.run, ctx.plan.flags(), script))

  return _follow(ctx, start, "trained")


def _fetch(ctx: Context) -> Outcome:
  box, run = ctx.remote(), ctx.tracker.run
  source = box.run(remote.adapter_sha(f"{remote.run_dir(run)}/adapter")).strip()
  saved = box.run(remote.adapter_sha(f"{remote.DISK_RUNS}/{run}/adapter")).strip()
  if not source:
    raise StageError("the trained adapter is missing on the machine")
  if source != saved:
    box.run(remote.save_adapter(run), timeout=900)
  ctx.tracker.note("Uploading the adapter to the training disk (checksum-verified)")
  try:
    box.run(remote.disk_push(remote.adapter_path(run).removesuffix("/adapter")), timeout=1800)
  except BoxError as error:
    raise StageError("the adapter did not reach the training disk intact") from error
  return f"Adapter on the training disk (sha256 {source[:12]}…)", False


def _cost(ctx: Context) -> None:
  if ctx.machine is None:
    return
  try:
    charged, hours = provider.usage(ctx.machine.instance_id)
  except ProviderError:  # one bad reply must not stop a paid session; the next poll retries
    return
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


type Step = tuple[str, str, Callable[[Context], Outcome]]
_RENT: tuple[Step, ...] = (("gpu", "Looking for a GPU", _gpu), ("connect", "Connecting", _connect))
_PREPARE: tuple[Step, ...] = (
  ("setup", "Checking the software", _setup),
  ("weights", "Checking the Gemma 4 weights", _weights),
)
STEPS: tuple[Step, ...] = (
  *_RENT,
  ("upload", "Checking the script and data on the machine", _upload),
  *_PREPARE,
  ("train", "Starting training", _train),
  ("fetch", "Saving the adapter", _fetch),
  ("finish", "Finishing", _finish),
)
_EXPECTED = (ProviderError, BoxError, StageError, subprocess.TimeoutExpired, OSError, ValueError)
ANSWERS = Path("lab/eval/answers")  # baseline answers, one JSONL per scored adapter


def _upload_prompts(ctx: Context) -> Outcome:
  scripts = tuple((Path(__file__).with_name(n), f"{remote.WORK}/{n}") for n in remote.SCORING)
  prompts = (ctx.plan.data, f"{remote.WORK}/data/baseline-prompts.jsonl")
  return _send(ctx, (*scripts, prompts))


def blend_name(blend: Sequence[tuple[str, float]]) -> str:
  """'blend-348527f7x50-fe607e71x50' for agathe-sft-348527f7-e2 and -fe607e71-e2 at 0.5 each."""
  parts = (f"{run.removeprefix('agathe-sft-').split('-')[0]}x{round(w * 100)}" for run, w in blend)
  return "blend-" + "-".join(parts)


def _blend(ctx: Context) -> None:
  """Build the blended adapter on the machine from its finished runs (merge_lora.py)."""
  plan, box = ctx.plan, ctx.remote()
  if box.run(remote.adapter_sha(f"{remote.run_dir(plan.continue_from)}/adapter")).strip():
    return
  for parent, _ in plan.blend:
    _restore(ctx, parent)
  ctx.tracker.note(f"Blending {', '.join(f'{run} x{weight:g}' for run, weight in plan.blend)}")
  box.run(remote.blend_adapters(plan.continue_from, plan.blend), timeout=900)


def known_base(answers: Path, prompts: Path, tokens: int, run: str, thinking: bool = False) -> str:
  """Gemma 4's own answers to `prompts` from an earlier scoring run at the same answer limit, as
  JSONL lines, or '' when no earlier run covers every prompt. Greedy decoding on the same
  weights repeats them, so a new run need not spend GPU time on them again."""
  stem = prompts.stem.removesuffix("-prompts")
  ids = {json.loads(line)["id"] for line in prompts.read_text().splitlines() if line.strip()}
  limit = (f"-t{tokens}" if tokens else "") + ("-think" if thinking else "")
  for path in sorted(answers.glob(f"{stem}-*.jsonl")):
    found = re.search(r"(?:-t\d+)?(?:-think)?$", path.stem)
    if path.stem == run or (found.group() if found else "") != limit:
      continue
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    base = {str(row["id"]): row for row in rows if row.get("variant") == "base"}
    if ids <= base.keys():
      return "".join(json.dumps(base[i], ensure_ascii=False) + "\n" for i in sorted(ids))
  return ""


def _answer(ctx: Context) -> Outcome:
  if ctx.plan.blend:
    _blend(ctx)

  def start() -> None:
    plan = ctx.plan
    out = f"{remote.run_dir(ctx.tracker.run)}/answers.jsonl"
    known = (
      ""
      if plan.samples
      else known_base(
        ctx.tracker.data_dir / ANSWERS,
        plan.data,
        plan.answer_tokens,
        ctx.tracker.run,
        plan.thinking,
      )
    )
    if known and not ctx.remote().run(f"test -e {out} && echo yes || true").strip():
      ctx.tracker.note("Reusing Gemma 4's answers from an earlier run; only the adapter answers")
      ctx.remote().run(f"mkdir -p $(dirname {out}) && cat > {out}", stdin=known.encode())
    ctx.remote().run(
      remote.start_answers(
        ctx.tracker.run, plan.continue_from, plan.samples, plan.answer_tokens, plan.answer_flags()
      )
    )

  return _follow(ctx, start, "answered every test question")


def _download(ctx: Context) -> Outcome:
  """Copy the answers (text only; the adapter never leaves the machine) to this Mac."""
  text = ctx.remote().run(f"cat {remote.run_dir(ctx.tracker.run)}/answers.jsonl", timeout=600)
  rows = sum(1 for line in text.splitlines() if line.strip())
  expected = (ctx.plan.samples or (1 if ctx.plan.adapter_only else 2)) * _lines(ctx.plan.data)
  if rows != expected:
    raise StageError(f"expected {expected} answers, found {rows}")
  target = ctx.tracker.data_dir / ANSWERS / f"{ctx.tracker.run}.jsonl"
  target.parent.mkdir(parents=True, exist_ok=True)
  target.write_text(text, encoding="utf-8")
  return f"{rows} answers saved to {ANSWERS / target.name}", False


SCORE_STEPS: tuple[Step, ...] = (
  *_RENT,
  ("upload", "Sending the answer script and the test questions", _upload_prompts),
  *_PREPARE,
  ("train", "Answering the test questions", _answer),
  ("fetch", "Downloading the answers", _download),
  STEPS[-1],
)
# Dashboard titles and plain explanations where scoring differs from training.
SCORE_TEXT = {
  "train": (
    "Answer the test questions",
    "Gemma 4 alone and Gemma 4 with Agathe's adapter answer the same held-out questions, "
    "with the same law excerpts, so their answers can be judged side by side.",
  ),
  "fetch": (
    "Download the answers",
    "Only the answers come back to this Mac; the trained adapter stays on the training disk.",
  ),
}


def score(plan: Plan, data_dir: Path) -> int:
  """Answer the baseline prompts (`plan.data`) with Gemma 4 and the adapter of
  `plan.continue_from`; same rent, reuse and delete rules as training."""
  # The prompt set names the run ('baseline-v1-prompts' -> 'baseline-v1', 'baseline-v1-named-
  # prompts' -> 'baseline-v1-named'), so other prompts never reuse or overwrite earlier answers.
  name = f"{plan.data.stem.removesuffix('-prompts')}-{plan.continue_from}"
  name += f"-t{plan.answer_tokens}" * bool(plan.answer_tokens) + "-think" * plan.thinking
  tracker = Tracker(data_dir=data_dir, run=name)
  for row in tracker.stages:
    if row["key"] in SCORE_TEXT:
      row["title"], row["help"] = SCORE_TEXT[str(row["key"])]
  tracker.begin("preflight", "Checking the test questions")
  times = f"{plan.samples} times by the adapter" if plan.samples else "twice"
  tracker.finish("preflight", f"{_lines(plan.data)} questions, each answered {times}")
  return _stages(Context(plan=plan, tracker=tracker, data_sha=sha256(plan.data)), SCORE_STEPS)


def run(plan: Plan, data_dir: Path) -> int:
  """Run every stage in order; stop at the first failure with a plain explanation."""
  data_sha = sha256(plan.data)
  tracker = Tracker(data_dir=data_dir, run=plan.run_name(data_sha))
  tracker.begin("preflight", "Checking the training data")
  tracker.finish("preflight", f"{_lines(plan.data):,} conversations, sha256 {data_sha[:12]}…")
  return _stages(Context(plan=plan, tracker=tracker, data_sha=data_sha), STEPS)


def _stages(ctx: Context, steps: tuple[Step, ...]) -> int:
  tracker = ctx.tracker
  for key, message, step in steps:
    tracker.begin(key, message)
    try:
      detail, skipped = step(ctx)
    except _EXPECTED as error:
      tracker.fail(key, str(error) or type(error).__name__)
      return 1
    tracker.finish(key, detail, skipped=skipped)
    if ctx.box is not None:
      # The finish stage may have deleted the machine; a lost log line must not keep the
      # session 'running' forever (the dashboard then reports it stopped, 2026-12-03).
      with suppress(BoxError):
        ctx.box.log(f"=== stage {key}: {detail}")
  tracker.complete(tracker.message)
  return 0
