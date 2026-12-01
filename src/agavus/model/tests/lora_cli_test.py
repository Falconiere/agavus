"""Reviewed row tampering must fail before a costly pilot model is opened."""

import json
from pathlib import Path

import pytest

from agavus.model.lora_cli import main


def test_changed_reviewed_rows_are_refused(
  tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
  report = tmp_path / "report.json"
  report.write_text(json.dumps({"train_sha256": "different"}))
  rows = tmp_path / "train.jsonl"
  rows.write_text("{}\n")
  result = main(
    [
      "train",
      "--base",
      str(tmp_path),
      "--tokenizer",
      "unused",
      "--out",
      "unused",
      "--steps",
      "1",
      "--train",
      str(rows),
      "--report",
      str(report),
    ]
  )
  assert result == 1
  assert "differ from the reviewed" in capsys.readouterr().out
