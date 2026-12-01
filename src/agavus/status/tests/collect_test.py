"""Tests for the status collectors against a real fixture tree (synthetic data only)."""

import json
import os
import subprocess
from contextlib import closing
from pathlib import Path

from agavus.status import collect
from agavus.store.registry import connect

REGISTRY = {
  "models": [
    {"id": "M1", "blind": "A", "name": "alpha"},
    {"id": "M2", "blind": "B", "name": "beta"},
    {"id": "M3", "blind": "Z", "name": "zeta"},
  ],
  "runs": {"phase1-H": ["M1"]},
  "round2": [
    # Real authority strings: the judge one contains the word "native", so a substring test
    # would misread it as the owner's verdict. Only the "user …" row is owner-native.
    {
      "model": "M1",
      "gate": "G1",
      "authority": "Claude Opus 5.5 high double-pass judge (cross-check; native authoritative)",
      "decided_at": "2026-11-30",
    },
    {
      "model": "M1",
      "gate": "G1+G2",
      "authority": "user summary 2026-11-29 (raw CSV pending)",
      "decided_at": "2026-11-29",
    },
    {
      "model": "M2",
      "gate": "G2",
      "authority": "Claude Opus 5.5 high double-pass judge (cross-check; native authoritative)",
      "decided_at": "2026-11-30",
    },
    # Neither owner nor judge: the gate source must be read, not assumed.
    {"model": "M3", "gate": "G0", "authority": "committee ruling", "decided_at": "2026-12-01"},
  ],
}
JUDGE = [
  {"candidate": "A", "name": "alpha-it", "avg_mean": 2.71, "avg_culture": 2.12},
  {"candidate": "C", "name": "gamma", "avg_mean": 3.29, "avg_culture": 2.88},
]
SCORES = (
  "item,model_blind_id,condition,score_1to5,CS,VAR,CULT,HALL,ORT,GER,REG,notes\n"
  "X1,A,neutral,4,0,0,0,0,0,0,0,ok\n"
  "X2,A,neutral,3,0,0,0,0,0,0,0,ok\n"
  "X3,A,neutral,,0,0,0,0,0,0,0,\n"
  "X1,B,neutral,5,0,0,0,0,0,0,0,ok\n"
  "X2,B,neutral,,0,0,0,0,0,0,0,\n"
)
RUNLOG = """# Run log

## 2026-11-29
- [x] finished step
- [ ] **score** the `D` transcripts

## 2026-11-30
- [ ] rerun base on the [same runtime](notes.md)
"""
OLD_PROBE = {
  "sampled": 30,
  "mean_lcs_ratio": 0.172,
  "rule": "ref_coverage>=0.85 and matched_chars>=60",
  "flagged_at_0.85": 0,
  "verdict": "clean",
}
NEW_PROBE = {
  "generated_at": "20261130T211500Z",
  "rule": "ratio >= 0.85 AND matched >= 60 chars, autojunk=False",
  "cases": 244,
  "flagged": 10,
  "flagged_from_memory": 10,
  "flagged_context_copy_only": 0,
  "verdict": "MEMORIZATION_RISK",
}


def _write_json(path: Path, value: object) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(json.dumps(value), encoding="utf-8")


def fluency_tree(root: Path) -> Path:
  """A small fluency workspace with every file the collectors read."""
  phase0 = root / "fluency" / "phase0"
  _write_json(phase0 / "registry.json", REGISTRY)
  _write_json(phase0 / "judge" / "judge_summary.json", JUDGE)
  (phase0 / "scores.csv").write_text(SCORES, encoding="utf-8")
  (phase0 / "RUNLOG.md").write_text(RUNLOG, encoding="utf-8")
  logs = root / "fluency" / "phase1" / "logs"
  old = logs / "memorization_z_old.json"
  _write_json(old, OLD_PROBE)
  _write_json(logs / "memorization_sftv2.json", NEW_PROBE)
  # The old shape has no generated_at, so its mtime orders it: pin it before the new probe.
  os.utime(old, (1_700_000_000, 1_700_000_000))
  return root / "fluency"


def test_candidates_join_registry_judge_and_native_scores(tmp_path: Path) -> None:
  result = collect.candidates(fluency_tree(tmp_path))
  assert result.error is None
  assert result.rows == (
    collect.Candidate("A", "M1", "alpha", 2.71, 2.12, "G1+G2", 2, 3, True, "native"),
    collect.Candidate("B", "M2", "beta", None, None, "G2", 1, 2, False, "judge"),
    collect.Candidate("C", "", "gamma", 3.29, 2.88, "", 0, 0, False, ""),
    collect.Candidate("Z", "M3", "zeta", None, None, "G0", 0, 0, False, "other"),
  )


def test_a_judge_verdict_is_never_an_owner_verdict(tmp_path: Path) -> None:
  """The judge authority mentions "native"; only a "user …" row may count as owner scoring."""
  rows = {row.blind: row for row in collect.candidates(fluency_tree(tmp_path)).rows}
  assert (rows["B"].native_verdict, rows["B"].gate_source) == (False, "judge")
  assert (rows["A"].native_verdict, rows["A"].gate_source) == (True, "native")


def test_memorization_reads_both_shapes_oldest_first(tmp_path: Path) -> None:
  probes = collect.memorization(fluency_tree(tmp_path)).probes
  summary = [
    (p.file, p.verdict, p.cases, p.flagged, p.flagged_from_memory, p.current) for p in probes
  ]
  assert summary == [
    ("memorization_z_old.json", "clean", 30, 0, None, False),
    ("memorization_sftv2.json", "MEMORIZATION_RISK", 244, 10, 10, True),
  ]


def test_open_items_are_plain_text_in_file_order(tmp_path: Path) -> None:
  assert collect.open_items(fluency_tree(tmp_path)) == collect.OpenItems(
    total=2, items=("score the D transcripts", "rerun base on the same runtime")
  )


def test_store_counts_rows_and_newest_stamps(tmp_path: Path) -> None:
  with closing(connect(tmp_path)) as conn:
    conn.execute("INSERT INTO models(id, name) VALUES ('M1', 'alpha')")
    conn.execute("INSERT INTO runs(id, label, kind) VALUES (1, 'phase1-H', 'eval')")
    conn.execute("INSERT INTO items(id, turns_json) VALUES ('X1', '[]')")
    conn.execute(
      "INSERT INTO transcripts(run_id, model_id, item_id, turns_json, generated_at)"
      " VALUES (1, 'M1', 'X1', '[]', '2026-11-30T10:00:00')"
    )
    conn.executemany(
      "INSERT INTO decisions(subject, decision, decided_at) VALUES (?, ?, ?)",
      [("gate", "hold", "2026-11-29"), ("probe", "rerun", "2026-11-30")],
    )
    conn.commit()
  result = collect.store(tmp_path)
  assert result.error is None
  filled = {name: rows for name, rows in result.counts.items() if rows}
  assert filled == {"models": 1, "runs": 1, "items": 1, "transcripts": 1, "decisions": 2}
  newest = (result.newest_decision, result.newest_transcript)
  assert newest == ("2026-11-30", "2026-11-30T10:00:00")


def test_repository_reads_branch_dirty_files_and_subjects(tmp_path: Path) -> None:
  def git(*arguments: str) -> None:
    settings = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    settings += ["-c", "commit.gpgsign=false", "-c", f"core.hooksPath={tmp_path / 'none'}"]
    subprocess.run(["git", *settings, *arguments], cwd=tmp_path, check=True, capture_output=True)

  git("init", "-b", "main")
  (tmp_path / "a.txt").write_text("a", encoding="utf-8")
  git("add", "a.txt")
  git("commit", "-m", "add first file")
  (tmp_path / "b.txt").write_text("b", encoding="utf-8")
  result = collect.repository(tmp_path)
  summary = (result.branch, result.dirty, result.subjects, result.error)
  assert summary == ("main", 1, ("add first file",), None)


def test_box_needs_exactly_one_running_instance() -> None:
  stopped = collect.Instance("agathe-a", "stopped", "RTX 4090", 2.5, 0.3, False, None)
  result = collect.box(collect.Gpu(available=True, instances=(stopped,)))
  assert (result.available, result.reason) == (
    False,
    "0 instances running; the log needs exactly one",
  )
  assert not collect.box(collect.Gpu(reason="fish not found")).available


def test_missing_sources_report_errors_instead_of_raising(tmp_path: Path) -> None:
  missing = tmp_path / "absent"
  results = (
    collect.store(missing),
    collect.candidates(missing),
    collect.memorization(missing),
    collect.open_items(missing),
    collect.repository(missing),
  )
  assert all(result.error for result in results)


def test_store_reader_sees_committed_rows_during_long_write(tmp_path: Path) -> None:
  with closing(connect(tmp_path)) as writer:
    writer.execute("PRAGMA journal_mode=WAL")
    writer.execute("INSERT INTO models(id,name) VALUES ('base','Agathe')")
    writer.commit()
    writer.execute("BEGIN EXCLUSIVE")
    writer.execute("INSERT INTO models(id,name) VALUES ('candidate','Agathe candidate')")
    during = collect.store(tmp_path)
    assert during.error is None
    writer.commit()
    after = collect.store(tmp_path)
    assert (during.counts["models"], after.counts["models"]) == (1, 2)


def test_store_reports_exclusive_maintenance_as_waiting(tmp_path: Path) -> None:
  with closing(connect(tmp_path)) as writer:
    writer.execute("PRAGMA journal_mode=DELETE")
    writer.execute("BEGIN EXCLUSIVE")
    result = collect.store(tmp_path)
    assert result.error is None
    assert result.busy
    assert result.counts == {}
