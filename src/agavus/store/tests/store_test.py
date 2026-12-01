"""Tests for the unified store ingest (co-located, tmp dirs, synthetic workspace)."""

import json
import sqlite3
from pathlib import Path

from agavus.store import ingest

TRANSCRIPT = """# Item X1 — assistente A

_condição: neutral | temp=0.7 top_p=0.9 max_tokens=600 | seed=42_

## Turno 1

**usuário:** oi

**assistente:** Olá!

---

Tchau!

---
_gerado em 2026-11-29 10:00:00 | wall 1.0s_
"""

# Two gate-math verdicts (combined + the one scored blind) plus two summary verdicts.
EXPECTED_VERDICTS = 4


def workspace(root: Path) -> Path:
  ws = root / "ws"
  (ws / "transcripts" / "A").mkdir(parents=True)
  reg = {
    "models": [
      {
        "id": "M1",
        "blind": "A",
        "name": "test-model",
        "base": "synthetic",
        "family": "test",
        "params_b": 1.0,
        "source": "fixture",
        "access": "local",
        "license": "MIT",
        "notes": "",
      }
    ],
    "runs": {"round1": ["M1"]},
    "items": [
      {"id": "X1", "turns": ["oi"], "dim": "A · Register", "title": "synthetic", "notes": "fixture"}
    ],
    "round2": [
      {
        "model": "M1",
        "mean": 4.0,
        "culture": 3.75,
        "cult_hall": 1,
        "var": 0,
        "gate": "G1",
        "note": "native scoring",
        "authority": "user native summary",
        "decided_at": "2026-11-29",
      },
      {
        "model": "M1",
        "mean": 3.5,
        "culture": 3.0,
        "cult_hall": 2,
        "var": 0,
        "gate": "G1",
        "note": "judge cross-check",
        "authority": "judge double pass",
        "decided_at": "2026-11-30",
      },
    ],
    "decisions": [
      {"subject": "s", "decision": "d", "authority": "test", "decided_at": "2026-11-29"}
    ],
    "config": {"temp": 0.7},
  }
  (ws / "registry.json").write_text(json.dumps(reg), encoding="utf-8")
  (ws / "blind_map.json").write_text(json.dumps({"M1": "A"}), encoding="utf-8")
  (ws / "transcripts" / "A" / "X1.md").write_text(TRANSCRIPT, encoding="utf-8")
  (ws / "scores.csv").write_text(
    "item,model_blind_id,condition,score_1to5,CS,VAR,CULT,HALL,ORT,GER,REG,notes\n"
    'X1,A,neutral,4,0,0,0,0,0,0,0,"ok"\n',
    encoding="utf-8",
  )
  return ws


def test_ingest_idempotent(tmp_path: Path) -> None:
  ws = workspace(tmp_path)
  first = ingest.ingest(ws, tmp_path / "data")
  second = ingest.ingest(ws, tmp_path / "data")
  assert first == second
  assert first["transcripts"] == 1
  assert first["scores"] == 1
  assert first["decisions"] == 1
  assert first["models"] == 1
  assert first["verdicts"] == EXPECTED_VERDICTS


def test_parser_keeps_horizontal_rules() -> None:
  turns = ingest.parse_turns(TRANSCRIPT)
  assert len(turns) == 1
  user, bot = turns[0]
  assert user == "oi"
  assert "Olá!" in bot
  assert "Tchau!" in bot


def test_round1_verdict_math(tmp_path: Path) -> None:
  ws = workspace(tmp_path)
  ingest.ingest(ws, tmp_path / "data")
  conn = connect_store(tmp_path)
  row = conn.execute(
    "SELECT mean, gates_json FROM verdicts WHERE authority LIKE 'gate math%' AND model_id IS NULL"
  ).fetchone()
  conn.close()
  assert row is not None
  assert row[0] == ingest.G0_MEAN
  assert '"G3": false' in row[1]


SUMMARY_VERDICTS = (
  "SELECT authority, decided_at, mean FROM verdicts WHERE model_id='M1'"
  " AND authority NOT LIKE 'gate math%' ORDER BY decided_at"
)


def connect_store(tmp_path: Path) -> sqlite3.Connection:
  return sqlite3.connect(tmp_path / "data" / "store" / "agathe.db")


def query_store(tmp_path: Path, sql: str) -> list[tuple[object, ...]]:
  conn = connect_store(tmp_path)
  rows = conn.execute(sql).fetchall()
  conn.close()
  return rows


def reingest_reworded(tmp_path: Path, section: str, field: str) -> dict[str, int]:
  """Ingest, reword one registry field, ingest again: a reword must not leave a stale twin."""
  ws = workspace(tmp_path)
  data = tmp_path / "data"
  ingest.ingest(ws, data)
  reg = json.loads((ws / "registry.json").read_text(encoding="utf-8"))
  for entry in reg[section]:
    entry[field] = str(entry[field]) + " (reworded)"
  (ws / "registry.json").write_text(json.dumps(reg), encoding="utf-8")
  return ingest.ingest(ws, data)


def test_summary_verdicts_keep_their_own_authority(tmp_path: Path) -> None:
  ws = workspace(tmp_path)
  ingest.ingest(ws, tmp_path / "data")
  counts = ingest.ingest(ws, tmp_path / "data")
  assert counts["verdicts"] == EXPECTED_VERDICTS
  assert query_store(tmp_path, SUMMARY_VERDICTS) == [
    ("user native summary", "2026-11-29", 4.0),
    ("judge double pass", "2026-11-30", 3.5),
  ]


def test_reworded_authority_does_not_duplicate(tmp_path: Path) -> None:
  reingest_reworded(tmp_path, "round2", "authority")
  assert [row[0] for row in query_store(tmp_path, SUMMARY_VERDICTS)] == [
    "user native summary (reworded)",
    "judge double pass (reworded)",
  ]


def test_reworded_decision_does_not_duplicate(tmp_path: Path) -> None:
  counts = reingest_reworded(tmp_path, "decisions", "decision")
  assert counts["decisions"] == 1
  assert query_store(tmp_path, "SELECT decision FROM decisions WHERE subject='s'") == [
    ("d (reworded)",)
  ]


def test_run_scoped_verdicts_survive_the_summary_rebuild(tmp_path: Path) -> None:
  """Only model-level summary rows belong to the export; a run-scoped verdict is not ours."""
  ws = workspace(tmp_path)
  ingest.ingest(ws, tmp_path / "data")
  conn = connect_store(tmp_path)
  run_id = conn.execute("SELECT id FROM runs LIMIT 1").fetchone()[0]
  conn.execute(
    "INSERT INTO verdicts(run_id, model_id, mean, authority, decided_at)"
    " VALUES (?, 'M1', 4.5, 'hand-written note', '2026-12-01')",
    (run_id,),
  )
  conn.commit()
  conn.close()
  counts = ingest.ingest(ws, tmp_path / "data")
  rows = query_store(tmp_path, "SELECT authority FROM verdicts WHERE model_id='M1'")
  assert counts["verdicts"] == EXPECTED_VERDICTS + 1
  assert sorted(str(row[0]) for row in rows) == [
    "hand-written note",
    "judge double pass",
    "user native summary",
  ]
