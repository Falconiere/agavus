"""Re-running a session resumes the same run, and stage helpers explain themselves plainly."""

import json
import subprocess
from pathlib import Path

import pytest

from agavus.gpu import remote
from agavus.gpu.box import Box, BoxError, box_at, sha256
from agavus.gpu.provider import _machine
from agavus.gpu.session import (
  BANNED_COUNTRIES,
  SCRIPTS,
  SSH_RETRIES,
  Context,
  Plan,
  StageError,
  _connect,
  _poll_patiently,
  _stages,
  _training_message,
  _wait,
  blend_name,
  gpu_lines,
  known_base,
  location,
)
from agavus.gpu.state import Tracker

PORT = 34111


def _context(folder: Path) -> Context:
  return Context(plan=Plan(data=Path("d")), tracker=Tracker(data_dir=folder, run="r"), data_sha="")


def test_same_data_and_length_give_the_same_run() -> None:
  digest = "03c1ee7df48878a7" + "0" * 48
  assert Plan(data=Path("d")).run_name(digest) == "agathe-sft-03c1ee7d-e1"
  assert Plan(data=Path("d"), steps=12).run_name(digest) == "agathe-sft-03c1ee7d-s12"
  assert Plan(data=Path("d"), epochs=2).run_name(digest) == "agathe-sft-03c1ee7d-e2"


def test_flags_choose_steps_over_epochs() -> None:
  assert Plan(data=Path("d"), steps=12).flags() == "--steps 12 --lr 0.0001"
  assert Plan(data=Path("d"), epochs=1.5).flags() == "--epochs 1.5 --lr 0.0001"


def test_continuing_gets_its_own_run_and_starts_from_the_adapter() -> None:
  plan = Plan(data=Path("d"), continue_from="agathe-sft-03c1ee7d-e1", learning_rate=5e-5)
  assert plan.run_name("0" * 64) == "agathe-sft-03c1ee7d-e1-plus-00000000-e1"
  start = "/workspace/local/agathe/runs/agathe-sft-03c1ee7d-e1/adapter"
  assert plan.flags() == f"--epochs 1 --lr 5e-05 --init-adapter {start}"
  assert "fluency-runs/agathe-sft-03c1ee7d-e1/adapter" in remote.restore_adapter(plan.continue_from)


def test_dpo_runs_on_top_of_an_adapter_and_sampling_asks_for_samples() -> None:
  plan = Plan(data=Path("d"), continue_from="agathe-sft-348527f7-e2", method="dpo")
  assert plan.run_name("ab12cd34" + "0" * 56) == "agathe-sft-348527f7-e2-dpo-ab12cd34-e1"
  started = remote.start_training(plan.run_name("0" * 64), plan.flags(), "dpo.py")
  assert "dpo.py --model" in started and "--init-adapter" in started
  assert "--samples 3 " in remote.start_answers("dpo-v1-x", "x", 3)
  assert "--samples" not in remote.start_answers("baseline-v1-x", "x")
  assert "--max-new-tokens 1000 " in remote.start_answers("baseline-v1-x-t1000", "x", 0, 1000)
  assert "--max-new-tokens" not in remote.start_answers("baseline-v1-x", "x")
  assert {name for _, name in SCRIPTS} >= {"dpo.py", "agavus/gpu/sft.py", "agavus/__init__.py"}
  assert all(local.is_file() for local, _ in SCRIPTS)


def test_a_blend_is_named_by_its_runs_and_merged_on_the_machine() -> None:
  blend = (("agathe-sft-348527f7-e2", 0.5), ("agathe-sft-fe607e71-e2", 0.5))
  assert blend_name(blend) == "blend-348527f7x50-fe607e71x50"
  merged = remote.blend_adapters(blend_name(blend), blend)
  assert f"--adapter {remote.run_dir('agathe-sft-348527f7-e2')}/adapter=0.5 " in merged
  assert merged.endswith(f"--out {remote.run_dir(blend_name(blend))}/adapter")
  assert all((Path(remote.__file__).parent / name).is_file() for name in remote.SCORING)


def test_gemma_answers_are_reused_only_from_a_run_at_the_same_limit(tmp_path: Path) -> None:
  prompts = tmp_path / "baseline-v1-named2-prompts.jsonl"
  prompts.write_text('{"id": "a", "messages": []}\n{"id": "b", "messages": []}\n')

  def run(name: str, ids: str) -> None:
    rows = [{"id": i, "variant": v, "answer": f"{v} {i}"} for i in ids for v in ("base", "agathe")]
    (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

  run("baseline-v1-named2-x-t1000", "ab")  # another answer limit
  run("baseline-v1-named2-y", "a")  # misses a question
  assert known_base(tmp_path, prompts, 0, "baseline-v1-named2-new") == ""
  run("baseline-v1-named2-z", "ab")
  rows = [json.loads(line) for line in known_base(tmp_path, prompts, 0, "new").splitlines()]
  assert [(r["id"], r["variant"], r["answer"]) for r in rows] == [
    ("a", "base", "base a"),
    ("b", "base", "base b"),
  ]
  assert known_base(tmp_path, prompts, 1000, "new").splitlines() == [
    json.dumps({"id": i, "variant": "base", "answer": f"base {i}"}) for i in "ab"
  ]
  assert known_base(tmp_path, prompts, 0, "baseline-v1-named2-z") == ""  # never its own run
  assert known_base(tmp_path, prompts, 0, "new", thinking=True) == ""  # thinking answers differ
  run("baseline-v1-named2-w-think", "ab")
  assert known_base(tmp_path, prompts, 0, "new", thinking=True).count('"base"') == len("ab")
  plan = Plan(data=prompts, thinking=True, adapter_only=True)
  assert "--thinking --adapter-only " in remote.start_answers(
    "x", "x", 0, 1200, plan.answer_flags()
  )
  assert "--thinking" not in remote.start_answers("x", "x", 0, 0, Plan(data=prompts).answer_flags())


def test_training_message_reads_like_a_sentence() -> None:
  message = _training_message({"step": 120, "total_steps": 940, "eta_seconds": 3854.0})
  assert message == "Training: step 120 of 940, about 64 min left"
  assert _training_message({"step": 0, "total_steps": 940, "eta_seconds": None}) == (
    "Training: step 0 of 940"
  )


def test_waiting_gives_up_with_what_it_waited_for(tmp_path: Path) -> None:
  ctx = _context(tmp_path)
  with pytest.raises(StageError, match="the training disk"):
    _wait(ctx, lambda: None, 0, "the training disk")
  assert _wait(ctx, lambda: "pronto", 1, "the training disk") == "pronto"


def test_connecting_without_a_machine_is_explained(tmp_path: Path) -> None:
  ctx = _context(tmp_path)
  with pytest.raises(StageError, match="no machine is rented"):
    _connect(ctx)


def test_unsafe_ssh_addresses_are_refused() -> None:
  with pytest.raises(BoxError):
    box_at("host; rm -rf /", 22, "root")
  with pytest.raises(BoxError):
    box_at("10.0.0.1", 0, "root")
  assert box_at("10.0.0.1", PORT, "root").port == PORT


def test_local_hash_matches_the_standard(tmp_path: Path) -> None:
  path = tmp_path / "a.txt"
  path.write_bytes(b"abc")
  assert sha256(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_remote_snippets_target_the_run_folder() -> None:
  assert "runs/agathe-sft-x-e1" in remote.train_status("agathe-sft-x-e1", 0)
  assert "--epochs 1" in remote.start_training("agathe-sft-x-e1", "--epochs 1")
  assert remote.MODEL_SHA256 in remote.WEIGHTS


def test_a_run_that_never_started_reads_as_stopped() -> None:
  # Linux pgrep matches its parent shell, whose command line holds the pattern; the check once
  # reported "running" forever there. (macOS pgrep skips ancestors, so it passes here either way.)
  done = subprocess.run(
    ["sh", "-c", remote.train_status("agathe-sft-never-started", 0)],
    capture_output=True,
    text=True,
    check=False,
  )
  assert done.stdout.splitlines()[:3] == ["stopped", "{}", "0"]


def test_machine_price_is_read_from_either_endpoint_shape() -> None:
  listed = _machine({"name": "agavus-fluency", "price_per_hour_brl": 9.75})
  single = _machine({"id": "1", "pricing": {"hourlyRateBrl": 9.75}, "connection": {"port": PORT}})
  assert listed.price_per_hour_brl == single.price_per_hour_brl
  assert single.instance_id == "1" and single.port == PORT
  assert _machine({"pricing": {"hourlyRateBrl": True}}).price_per_hour_brl is None


def test_gpu_log_keeps_readable_lines_only() -> None:
  text = "Loading weights\r 10%|█         | 1/10 [00:01<00:09]\r100%|██████████| 10/10\n"
  text += "{'loss': '2.266', 'grad_norm': '3.094'}\nstep 10/12 · loss 2.266 · lr 9.0e-05\n\n"
  text += "\x1b[A\x1b[A{'eval_loss': '1.208'}\n"
  assert gpu_lines(text) == ["Loading weights", "step 10/12 · loss 2.266 · lr 9.0e-05"]


def test_machine_location_is_read_and_china_is_banned() -> None:
  raw = '{"city": "Hohhot", "region": "Inner Mongolia", "country": "CN", "org": "AS4134"}'
  country, place = location(raw)
  assert country in BANNED_COUNTRIES and place == "Hohhot, CN, AS4134"
  assert location('{"city": "Stockholm", "country": "SE"}')[0] not in BANNED_COUNTRIES
  assert location("curl: timed out") == ("?", "unknown location")


def _flaky(drops: int) -> Box:
  """A machine whose SSH drops `drops` times before reporting a finished run."""
  replies = iter([""] * drops + ["done\n{}\n0\n"])

  class Flaky(Box):
    def run(self, remote: str, *, timeout: float = 120, stdin: bytes | None = None) -> str:
      reply = next(replies)
      if not reply:
        raise BoxError("remote command failed (exit 255): ")
      return reply

  return Flaky("h", PORT, "root")


def test_following_rides_out_short_ssh_drops(tmp_path: Path) -> None:
  ctx = _context(tmp_path)
  ctx.sleep = lambda _: None
  ctx.box = _flaky(SSH_RETRIES - 1)
  assert _poll_patiently(ctx, "r") == "done"
  ctx.box = _flaky(SSH_RETRIES)
  with pytest.raises(BoxError):
    _poll_patiently(ctx, "r")


def test_only_the_needed_adapter_moves_to_and_from_the_disk_checksum_verified() -> None:
  path = remote.adapter_path("agathe-sft-448e1f7e-e2")
  assert path == "agavus/fluency-runs/agathe-sft-448e1f7e-e2/adapter"
  pull, push = remote.disk_pull(path), remote.disk_push(path)
  assert f'"DISCO:$DISK_BUCKET/{path}" /workspace/disco/{path}' in pull
  assert f'/workspace/disco/{path} "DISCO:$DISK_BUCKET/{path}"' in push
  for command in (pull, push):
    assert "rclone check" in command and "--checksum" in command
    assert "pkill -CONT -x rclone" in command  # the provider's own copy always resumes
    assert "echo $" not in command and "cat /etc" not in command  # credentials never printed


def test_a_session_completes_even_when_its_machine_is_already_gone(tmp_path: Path) -> None:
  ctx = _context(tmp_path)
  ctx.box = box_at("127.0.0.1", 9, "root")  # nothing listens: like a deleted machine
  steps = (("finish", "Finishing", lambda _: ("Done. Machine deleted", False)),)
  assert _stages(ctx, steps) == 0 and ctx.tracker.state == "complete"
