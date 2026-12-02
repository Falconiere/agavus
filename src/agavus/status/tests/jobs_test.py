"""Job records: what a job publishes is what the dashboard reads; damaged records are skipped."""

import json
from dataclasses import replace
from pathlib import Path
from typing import cast

from agavus.status.api import Sources, live_payload
from agavus.status.jobs import JOBS, Job, Meter, jobs
from agavus.status.page import PAGE

JOB = Job("embed-test", "Embed test", "Turns texts into vectors.", "mac", "passages", 0, 10)


def test_published_progress_reaches_the_live_document(tmp_path: Path) -> None:
  meter = Meter(tmp_path, JOB)
  meter.update(4, detail="halfway", cost_brl=1.5)
  meter.update(10, state="complete")
  listed = live_payload(Sources(tmp_path))["jobs"]
  assert isinstance(listed, list)
  (found,) = cast(list[dict[str, object]], listed)
  assert (found["done"], found["total"], found["state"]) == (10, 10, "complete")
  assert (found["detail"], found["cost_brl"], found["where"]) == ("halfway", 1.5, "mac")
  assert found["rate_per_minute"] is None  # too little time has passed for a real rate


def test_damaged_or_unknown_records_are_left_out(tmp_path: Path) -> None:
  Meter(tmp_path, JOB).update(3)
  folder = tmp_path / JOBS
  (folder / "broken.json").write_text("{not json", encoding="utf-8")
  bad = json.loads((folder / "embed-test.json").read_text(encoding="utf-8")) | {"where": "moon"}
  (folder / "bad.json").write_text(json.dumps(bad), encoding="utf-8")
  assert [job["key"] for job in jobs(tmp_path)] == ["embed-test"]
  assert jobs(tmp_path / "missing") == []


def test_page_has_the_jobs_card() -> None:
  assert 'id="jobs-card"' in PAGE and "function paintJobs" in PAGE


def test_a_slow_job_sets_its_own_window_and_stale_threshold(tmp_path: Path) -> None:
  slow = Job(
    "collect-test", "Collect", "Reviews dialogues.", "mac", "dialogues", 0, 500, stale_after=1200
  )
  Meter(tmp_path, slow, window=3600).update(7)
  (found,) = jobs(tmp_path)
  assert (found["stale_after"], found["done"], found["total"]) == (1200, 7, 500)
  assert "rateText" in PAGE and "j.stale_after" in PAGE


def test_running_jobs_are_listed_first(tmp_path: Path) -> None:
  Meter(tmp_path, replace(JOB, key="old")).update(10, state="complete")
  Meter(tmp_path, replace(JOB, key="live")).update(3)
  assert [job["key"] for job in jobs(tmp_path)] == ["live", "old"]
