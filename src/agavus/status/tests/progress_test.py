"""Progress records are published atomically and read back whole."""

import json
from pathlib import Path

from agavus.status.progress import EVENTS, Activity, record


def test_record_publishes_one_json_file_per_task(tmp_path: Path) -> None:
  record(tmp_path, "teacher", Activity("Scored", "Gemma", 2, 3, 1))

  document = json.loads((tmp_path / EVENTS / "teacher.json").read_text(encoding="utf-8"))

  assert document["stage"] == "Scored"
  assert (document["done"], document["total"], document["accepted"]) == (2, 3, 1)
  assert document["updated"].endswith("+00:00")


def test_record_replaces_the_previous_event_and_leaves_no_partial_file(tmp_path: Path) -> None:
  record(tmp_path, "student", Activity("Training", "step 1", 1, 10))
  record(tmp_path, "student", Activity("Training", "step 2", 2, 10))

  document = json.loads((tmp_path / EVENTS / "student.json").read_text(encoding="utf-8"))

  assert (document["detail"], document["accepted"]) == ("step 2", None)
  assert [path.name for path in (tmp_path / EVENTS).iterdir()] == ["student.json"]
