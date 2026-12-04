"""The trainer's split is stable across runs and its progress file is always complete JSON."""

import json
from pathlib import Path
from typing import cast

from transformers import TrainerState

from agavus.gpu.sft import SFT_KEYS, VALID_ROWS, Progress, readable, split, starting_loss

ROWS = 250
STEP, TOTAL, LOSS, VALIDATION = 10, 100, 1.5, 1.4


def _lines(count: int) -> list[str]:
  return [
    json.dumps(
      {
        "messages": [
          {"role": "user", "content": f"q{i}"},
          {"role": "assistant", "content": f"a{i}"},
        ],
        "extra": i,
      }
    )
    for i in range(count)
  ]


def test_split_is_seeded_and_disjoint() -> None:
  train, valid = split([*_lines(ROWS), ""])
  again_train, again_valid = split(_lines(ROWS))
  assert (train, valid) == (again_train, again_valid)
  assert len(valid) == VALID_ROWS and len(train) == ROWS - VALID_ROWS
  assert all(set(row) == {"messages"} for row in train + valid)
  assert not {json.dumps(row) for row in train} & {json.dumps(row) for row in valid}


def test_thinking_rows_keep_their_switch_and_others_get_it_off() -> None:
  thinking = json.loads(_lines(1)[0]) | {"chat_template_kwargs": {"enable_thinking": True}}
  lines = [json.dumps(thinking), *_lines(VALID_ROWS + 1)[1:]]
  rows = [row for half in split(lines, SFT_KEYS) for row in half]
  switches = [row["chat_template_kwargs"] for row in rows]
  assert switches.count({"enable_thinking": True}) == 1
  assert switches.count({"enable_thinking": False}) == VALID_ROWS
  assert all(set(row) == set(SFT_KEYS) for row in rows)


def test_progress_records_losses_and_eta(tmp_path: Path) -> None:
  path = tmp_path / "progress.json"
  progress = Progress(path, "run-1")
  state = TrainerState()
  state.global_step, state.max_steps, state.epoch = 0, TOTAL, 0.0
  progress.publish(state, "training")
  state.global_step = STEP
  progress.record(STEP, {"loss": LOSS, "learning_rate": 1e-4})
  progress.record(STEP, {"eval_loss": VALIDATION})
  progress.publish(state, "training")
  document = cast(dict[str, object], json.loads(path.read_text(encoding="utf-8")))
  assert document["step"] == STEP and document["total_steps"] == TOTAL
  assert document["loss"] == LOSS and document["validation_loss"] == VALIDATION
  assert isinstance(document["eta_seconds"], float) and document["eta_seconds"] >= 0
  assert document["history"] == [
    {"step": STEP, "loss": LOSS, "validation_loss": None},
    {"step": STEP, "loss": None, "validation_loss": VALIDATION},
  ]
  assert not path.with_suffix(".part").exists()


def test_log_line_reads_plainly() -> None:
  line = readable(STEP, TOTAL, {"loss": LOSS, "learning_rate": 9e-05, "grad_norm": True})
  assert line == "step 10/100 · loss 1.500 · lr 9.0e-05"
  assert readable(STEP, TOTAL, {"eval_loss": "1.4"}) == "step 10/100 · validation loss 1.400"
  assert readable(STEP, TOTAL, {"train_runtime": 100.4}) is None


def test_string_metrics_are_stored_as_numbers(tmp_path: Path) -> None:
  progress = Progress(tmp_path / "progress.json", "run-1")
  progress.record(STEP, {"eval_loss": "1.4", "loss": "n/a"})
  assert progress.last["validation_loss"] == VALIDATION and "loss" not in progress.last


def test_starting_loss_is_the_step_zero_validation() -> None:
  history: list[dict[str, object]] = [
    {"step": 0, "loss": None, "validation_loss": VALIDATION},
    {"step": 100, "loss": None, "validation_loss": LOSS},
  ]
  assert starting_loss(history) == VALIDATION
  assert starting_loss(history[1:]) is None
