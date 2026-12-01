"""Only distinct everyday conversations enter the fluency stage."""

import json
from pathlib import Path

import pytest

from agavus.model.dialogues.everyday_teacher import SOURCE
from agavus.model.fluency_pilot import TrainingProgress, _everyday
from agavus.model.sft import Conversation, save_conversations


def test_reserved_dialogue_and_wrong_source_are_excluded(tmp_path: Path) -> None:
  row = Conversation(
    (("user", "Bom dia"), ("assistant", "Bom dia!")), SOURCE, "fixture-a", "synthetic"
  )
  other = Conversation(
    (("user", "Outra pergunta"), ("assistant", "Sim")), "different", "fixture-b", "synthetic"
  )
  path = tmp_path / "example.jsonl"
  save_conversations(path, [row, other, row])
  assert _everyday(path, set()) == [row]
  with pytest.raises(ValueError, match="no eligible"):
    _everyday(path, {row.turns})


def test_heartbeat_records_actual_updates_and_terminal_state(tmp_path: Path) -> None:
  path = tmp_path / "status" / "training.json"
  live = TrainingProgress(path, Path("fixture"))
  live.publish("initializing")
  assert json.loads(path.read_bytes())["seconds_per_step"] is None
  live.observe((3, 3))
  live.loss = 2.5
  live.publish("complete")
  record = json.loads(path.read_bytes())
  assert (record["run"], record["stage"], record["step"], record["total_steps"]) == (
    "fixture",
    "complete",
    3,
    3,
  )
  assert record["seconds_per_step"] >= 0
  assert record["validation_loss"] == live.loss
