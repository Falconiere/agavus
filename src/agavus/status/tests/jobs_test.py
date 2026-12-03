"""Job records: what a job publishes is what the dashboard reads; damaged records are skipped."""

import json
from dataclasses import replace
from http import HTTPStatus
from pathlib import Path
from typing import cast

from agavus.status.api import ACTION, Sources, live_payload, respond_post
from agavus.status.jobs import ARCHIVE, JOBS, Job, Meter, archive, jobs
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


def test_finished_jobs_are_archived_never_deleted_and_running_ones_stay(tmp_path: Path) -> None:
  Meter(tmp_path, JOB).update(10, state="complete")
  Meter(tmp_path, replace(JOB, key="still-going", title="Still going")).update(2)
  Meter(tmp_path, replace(JOB, key="gave-up", title="Gave up")).update(1, state="failed")
  assert archive(tmp_path, "still-going") == [] and archive(tmp_path, "../escape") == []
  assert archive(tmp_path, "embed-test") == ["embed-test"]
  assert archive(tmp_path) == ["gave-up"]  # every finished one; the running job stays
  assert [job["key"] for job in jobs(tmp_path)] == ["still-going"]
  kept = sorted(path.name.split("-20")[0] for path in (tmp_path / ARCHIVE).glob("*.json"))
  assert kept == ["embed-test", "gave-up"]


def test_only_the_dashboard_can_archive(tmp_path: Path) -> None:
  Meter(tmp_path, JOB).update(10, state="complete")
  sources = Sources(tmp_path)
  status, _, body = respond_post("/api/jobs/embed-test/archive", None, sources)
  assert status == HTTPStatus.FORBIDDEN and jobs(tmp_path)
  status, _, body = respond_post("/api/jobs/embed-test/archive", ACTION[1], sources)
  assert status == HTTPStatus.OK and json.loads(body) == {"archived": ["embed-test"]}
  assert respond_post("/api/nope", ACTION[1], sources)[0] == HTTPStatus.NOT_FOUND
  assert 'id="jobs-archive"' in PAGE and "X-Agathe-Action" in PAGE
