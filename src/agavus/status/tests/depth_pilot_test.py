"""Atomic depth-pilot snapshots remain readable while the benchmark runs."""

import json
from pathlib import Path
from typing import cast

import pytest

from agavus.status.depth_pilot import activity, dialogue_progress, pilot, training


def _snapshot(
  candidate: str,
  stage: str,
  rate: float | None,
  loss: float | None,
) -> dict[str, object]:
  return {
    "candidate": candidate,
    "layers": 22,
    "width": 2048,
    "hidden": 5440,
    "heads": 32,
    "kv_heads": 8,
    "parameters": 1_033_201_664,
    "stage": stage,
    "processed_tokens": 2,
    "tokens_per_second": rate,
    "peak_memory_bytes": 4_294_967_296,
    "validation_loss": loss,
    "checkpoint": "pilot.pt",
    "updated_at": "2026-12-01T00:00:00+00:00",
    "previous_tokens": 0,
    "training_seconds": None,
    "optimizer_steps": None,
  }


@pytest.mark.parametrize(
  ("stage", "rate", "loss"),
  [
    ("initializing", None, None),
    ("timed", 12.5, None),
    ("complete", 12.5, 1.25),
  ],
)
def test_pilot_accepts_initial_timed_and_complete_rows(
  tmp_path: Path, stage: str, rate: float | None, loss: float | None
) -> None:
  snapshot = tmp_path / "lab/depth-pilot/wide/progress.json"
  snapshot.parent.mkdir(parents=True)
  expected = _snapshot("wide", stage, rate, loss)
  expected["target_tokens"] = None
  snapshot.write_text(json.dumps(expected), encoding="utf-8")

  result = pilot(tmp_path)

  records = {str(row["candidate"]): row for row in cast(list[dict[str, object]], result["records"])}
  assert records["wide"] == expected
  assert records["two-million"]["error"] == "Awaiting snapshot"


def test_pilot_polls_replaced_atomic_snapshot_during_collection(tmp_path: Path) -> None:
  snapshot = tmp_path / "lab/depth-pilot/wide/progress.json"
  snapshot.parent.mkdir(parents=True)
  initial = _snapshot("wide", "timed", 12.5, None)
  initial["target_tokens"] = None
  snapshot.write_text(json.dumps(initial), encoding="utf-8")

  first = pilot(tmp_path)
  next_snapshot = snapshot.with_name("next.json")
  expected = _snapshot("wide", "complete", 12.5, 1.25)
  expected["target_tokens"] = None
  next_snapshot.write_text(json.dumps(expected), encoding="utf-8")
  next_snapshot.replace(snapshot)
  second = pilot(tmp_path)

  first_records = cast(list[dict[str, object]], first["records"])
  second_records = cast(list[dict[str, object]], second["records"])
  assert first_records[2] == initial
  assert second_records[2] == expected


def test_pilot_keeps_invalid_snapshot_out_of_the_dashboard(tmp_path: Path) -> None:
  snapshot = tmp_path / "lab/depth-pilot/deep/progress.json"
  snapshot.parent.mkdir(parents=True)
  snapshot.write_text('{"candidate": "deep"}', encoding="utf-8")

  result = pilot(tmp_path)

  records = cast(list[dict[str, object]], result["records"])
  assert records[0]["error"] == "Awaiting snapshot"
  assert records[3]["error"] == "Incomplete snapshot"


def test_activity_reads_current_work_without_a_candidate_snapshot(tmp_path: Path) -> None:
  snapshot = tmp_path / "lab/depth-pilot/activity.json"
  snapshot.parent.mkdir(parents=True)
  expected = {
    "stage": "timed",
    "detail": "step 12/25",
    "updated_at": "2026-12-01T00:00:00+00:00",
  }
  snapshot.write_text(json.dumps(expected), encoding="utf-8")

  assert activity(tmp_path) == expected


def test_training_reads_atomic_research_snapshot_with_optional_quality_metrics(
  tmp_path: Path,
) -> None:
  """Catch live training snapshots being conflated with candidate or legal verdict data."""
  snapshot = tmp_path / "lab/depth-pilot/training.json"
  snapshot.parent.mkdir(parents=True)
  expected = {
    "run": "fluency-sft-01",
    "stage": "training",
    "step": 12,
    "total_steps": 25,
    "seconds_per_step": 4.5,
    "validation_loss": 1.25,
    "updated_at": "2026-12-01T00:00:00+00:00",
    "fluency_score": 3.5,
    "adequacy_score": None,
    "judge": "reviewer-v1",
    "reviewed_run": "base-01",
    "legal_solved": 8,
    "legal_total": 12,
    "legal_run": "legal-holdout-01",
    "capability_summary": "Development probe: 2 of 4 correct.",
  }
  snapshot.write_text(
    json.dumps(
      {
        key: expected[key]
        for key in (
          "run",
          "stage",
          "step",
          "total_steps",
          "seconds_per_step",
          "validation_loss",
          "updated_at",
        )
      }
    ),
    encoding="utf-8",
  )
  quality = snapshot.with_name("training-quality.json")
  quality.write_text(
    json.dumps(
      {
        key: expected[key]
        for key in expected
        if key
        not in {
          "run",
          "stage",
          "step",
          "total_steps",
          "seconds_per_step",
          "validation_loss",
          "updated_at",
        }
      }
    ),
    encoding="utf-8",
  )

  assert training(tmp_path) == {"state": "ready"} | expected


def test_dialogue_progress_reads_atomic_one_gib_review_heartbeat(tmp_path: Path) -> None:
  """Catch dashboard review counts being read from a mutable dialogue database instead of JSON."""
  snapshot = tmp_path / "lab/depth-pilot/dialogue-progress.json"
  snapshot.parent.mkdir(parents=True)
  expected = {
    "accepted": 8,
    "reviewed": 12,
    "duplicates": 3,
    "bytes": 1_073_741_900,
    "target_bytes": 1_073_741_824,
    "updated_at": "2026-12-01T00:00:00+00:00",
    "stage": "complete",
    "review_batch": "batch-12",
    "reviewers": [
      {
        "model": "Qwen",
        "reviewed": 12,
        "mean_fluency": 3.5,
        "mean_adequacy": 3.0,
        "supported": 10,
      }
    ],
  }
  snapshot.write_text(json.dumps(expected), encoding="utf-8")

  assert dialogue_progress(tmp_path) == {"state": "ready"} | expected


def test_training_accepts_a_sparse_quality_snapshot(tmp_path: Path) -> None:
  """Catch optional judge fields raising a KeyError when a reviewer supplies one measurement."""
  folder = tmp_path / "lab/depth-pilot"
  folder.mkdir(parents=True)
  folder.joinpath("training.json").write_text(
    json.dumps(
      {
        "run": "pass-4",
        "stage": "evaluating",
        "step": 1,
        "total_steps": 1,
        "seconds_per_step": None,
        "validation_loss": None,
        "updated_at": "2026-12-01T00:00:00+00:00",
      }
    ),
    encoding="utf-8",
  )
  folder.joinpath("training-quality.json").write_text(json.dumps({"judge": "reviewer-v2"}))

  result = training(tmp_path)
  assert result["judge"] == "reviewer-v2"
  assert result["fluency_score"] is None


def test_training_reads_validates_optional_research_index_snapshot(tmp_path: Path) -> None:
  """Research coverage is a separate atomic record, not inferred from training progress."""
  snapshot = tmp_path / "lab/depth-pilot/research-index.json"
  snapshot.parent.mkdir(parents=True)
  expected = {
    "statutes": 2,
    "publications": 3,
    "validation": 4,
    "asr": 5,
    "examples": 6,
    "reference": 7,
    "court_documents": 8,
    "web_documents": 9,
    "updated_at": "2026-12-01T00:00:00+00:00",
  }
  snapshot.write_text(json.dumps(expected), encoding="utf-8")
  result = training(tmp_path)
  assert result["research_index"] == {"state": "ready"} | expected
  expected["asr"] = -1
  snapshot.write_text(json.dumps(expected), encoding="utf-8")
  invalid = cast(dict[str, object], training(tmp_path)["research_index"])
  assert invalid["state"] == "invalid"
