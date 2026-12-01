"""Idempotent ingest of a pt-BR fluency workspace into the unified store.

Reads only: registry.json export, blind_map.json, scores.csv and transcript markdown.
Source workspaces are never modified (docs/store.md import/attach invariant).
"""

import csv
import json
import re
import sqlite3
from pathlib import Path
from typing import TypedDict, cast

from agavus.store import registry

FLAGS = ("cs", "var", "cult", "hall", "ort", "ger", "reg")
# Pre-registered Phase 0 gate thresholds (docs/research/pt-br-phase0-eval.md §3, ratified).
G0_MEAN = 4.0
G0_DIM = 3.5
G0_MAX_CULT_HALL = 1
G2_CULTURE = 3.0
G2_CULT_HALL = 4
G3_MEAN = 3.0
ScoreRow = tuple[str, str, int, int, int, int, int, int, int, int]


class Model(TypedDict):
  id: str
  blind: str | None
  name: str
  base: str
  family: str
  params_b: float | None
  source: str
  access: str
  license: str
  notes: str


class Item(TypedDict):
  id: str
  turns: list[str]
  dim: str
  title: str
  notes: str


class Round2(TypedDict):
  """A post-round-1 scoring summary: the owner's native means or the judge cross-check."""

  model: str
  mean: float
  culture: float
  cult_hall: int
  var: int
  gate: str
  note: str
  authority: str
  decided_at: str


class Decision(TypedDict):
  subject: str
  decision: str
  authority: str
  decided_at: str


class Registry(TypedDict):
  models: list[Model]
  runs: dict[str, list[str]]
  items: list[Item]
  round2: list[Round2]
  decisions: list[Decision]
  config: dict[str, object]


def parse_turns(text: str) -> list[tuple[str, str]]:
  """Turn pairs from a transcript; markdown --- rules inside replies are content."""
  turns: list[tuple[str, str]] = []
  for chunk in re.split(r"^## Turno \d+\s*$", text, flags=re.M)[1:]:
    user = re.search(r"\*\*usuário:\*\*\s*(.*?)\s*\*\*assistente:\*\*", chunk, re.S)
    bot = re.search(r"\*\*assistente:\*\*\s*(.*?)(?=\n## Turno |\n---\n_gerado|\Z)", chunk, re.S)
    turns.append((user.group(1).strip() if user else "", bot.group(1).strip() if bot else ""))
  return turns


def ingest_models(conn: sqlite3.Connection, models: list[Model]) -> None:
  for m in models:
    conn.execute(
      "INSERT OR REPLACE INTO models VALUES (?,?,?,?,?,?,?,?,?,?)",
      (
        m["id"],
        m["blind"],
        m["name"],
        m["base"],
        m["family"],
        m["params_b"],
        m["source"],
        m["access"],
        m["license"],
        m["notes"],
      ),
    )


def ingest_runs(conn: sqlite3.Connection, reg: Registry) -> None:
  config = json.dumps(reg["config"], ensure_ascii=False)
  for label, mids in reg["runs"].items():
    conn.execute(
      "INSERT OR IGNORE INTO runs(label, kind, config_json, status) VALUES (?,?,?,?)",
      (label, "eval", config, "generated"),
    )
    rid = int(conn.execute("SELECT id FROM runs WHERE label=?", (label,)).fetchone()[0])
    for mid in mids:
      conn.execute("INSERT OR REPLACE INTO run_models VALUES (?,?)", (rid, mid))


def ingest_items(conn: sqlite3.Connection, items: list[Item]) -> None:
  for it in items:
    conn.execute(
      "INSERT OR REPLACE INTO items VALUES (?,?,?,?,?,?)",
      (
        it["id"],
        it["dim"],
        it["title"],
        json.dumps(it["turns"], ensure_ascii=False),
        it["notes"],
        "v1",
      ),
    )


def ingest_transcripts(conn: sqlite3.Connection, workspace: Path, reg: Registry) -> None:
  blind_map = cast(dict[str, str], json.loads((workspace / "blind_map.json").read_text()))
  mid_of_blind = {v: k for k, v in blind_map.items()}
  run_of_mid = {mid: label for label, mids in reg["runs"].items() for mid in mids}
  for folder in sorted((workspace / "transcripts").iterdir()):
    if not folder.is_dir() or folder.name not in mid_of_blind:
      continue
    mid = mid_of_blind[folder.name]
    rid = int(conn.execute("SELECT id FROM runs WHERE label=?", (run_of_mid[mid],)).fetchone()[0])
    for path in sorted(folder.glob("*.md")):
      text = path.read_text(encoding="utf-8")
      turns = [{"user": u, "assistant": a} for u, a in parse_turns(text)]
      cond = re.search(r"^_condição:.*_$", text, re.M)
      foot = re.search(r"_gerado em ([\d\- :]+) \| wall ([\d.]+)s_", text)
      conn.execute(
        "INSERT INTO transcripts(run_id, model_id, item_id, blind, turns_json, gen_params,"
        " wall_s, generated_at) VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(run_id, model_id, item_id)"
        " DO UPDATE SET turns_json=excluded.turns_json, gen_params=excluded.gen_params,"
        " wall_s=excluded.wall_s, generated_at=excluded.generated_at",
        (
          rid,
          mid,
          path.stem,
          folder.name,
          json.dumps(turns, ensure_ascii=False),
          cond.group(0) if cond else None,
          float(foot.group(2)) if foot else None,
          foot.group(1) if foot else None,
        ),
      )


def ingest_scores(conn: sqlite3.Connection, workspace: Path) -> None:
  with (workspace / "scores.csv").open(encoding="utf-8") as fh:
    for row in csv.DictReader(fh):
      found = conn.execute(
        "SELECT t.id FROM transcripts t JOIN runs r ON t.run_id=r.id"
        " WHERE r.label='round1' AND t.blind=? AND t.item_id=?",
        (row["model_blind_id"], row["item"]),
      ).fetchone()
      if found is None:
        continue
      score = int(row["score_1to5"]) if row["score_1to5"].strip() else None
      flags = [int(row[k.upper()] or 0) for k in FLAGS]
      conn.execute(
        "INSERT INTO scores(transcript_id, judge, score, cs, var, cult, hall, ort, ger, reg,"
        " notes, scored_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)"
        " ON CONFLICT(transcript_id, judge) DO UPDATE SET score=excluded.score,"
        " cs=excluded.cs, var=excluded.var, cult=excluded.cult, hall=excluded.hall,"
        " ort=excluded.ort, ger=excluded.ger, reg=excluded.reg, notes=excluded.notes",
        (int(found[0]), "user", score, *flags, row["notes"], "2026-11-29"),
      )


def round1_verdicts(conn: sqlite3.Connection) -> None:
  rid = int(conn.execute("SELECT id FROM runs WHERE label='round1'").fetchone()[0])
  conn.execute("DELETE FROM verdicts WHERE run_id=? AND authority LIKE 'gate math%'", (rid,))
  rows = cast(
    list[ScoreRow],
    conn.execute(
      "SELECT t.blind, t.item_id, s.score, s.cs, s.var, s.cult, s.hall, s.ort, s.ger, s.reg"
      " FROM scores s JOIN transcripts t ON s.transcript_id=t.id WHERE t.run_id=?",
      (rid,),
    ).fetchall(),
  )
  for scope in ("combined", *(sorted({r[0] for r in rows}))):
    sel = [r for r in rows if scope == "combined" or r[0] == scope]
    if not sel:
      continue
    mean = sum(r[2] for r in sel) / len(sel)
    dims = {
      d: round(sum(r[2] for r in sel if r[1][0] == d) / len([r for r in sel if r[1][0] == d]), 2)
      for d in "ABCDEFGH"
      if any(r[1][0] == d for r in sel)
    }
    flags = {k.upper(): sum(cast(int, r[i]) for r in sel) for i, k in enumerate(FLAGS, start=3)}
    gates = {
      "G0": mean >= G0_MEAN
      and all(v >= G0_DIM for v in dims.values())
      and flags["VAR"] == 0
      and flags["CULT"] + flags["HALL"] <= G0_MAX_CULT_HALL,
      "G2": dims.get("C", 5.0) < G2_CULTURE or flags["CULT"] + flags["HALL"] >= G2_CULT_HALL,
      "G3": mean < G3_MEAN,
    }
    conn.execute(
      "INSERT INTO verdicts(run_id, model_id, mean, dim_means_json, flags_json, gates_json,"
      " summary, authority, decided_at) VALUES (?,?,?,?,?,?,?,?,?)",
      (
        rid,
        None if scope == "combined" else scope,
        round(mean, 2),
        json.dumps(dims),
        json.dumps(flags),
        json.dumps(gates),
        "round-1 quick pass",
        "gate math on scores.csv",
        "2026-11-29",
      ),
    )


def ingest_round2(conn: sqlite3.Connection, entries: list[Round2]) -> None:
  """Replace the summary verdicts the export owns.

  Keying the delete on the authority text left a stale twin whenever that wording changed, so
  the export is the source of truth. The delete is scoped to model-level summary rows: gate
  math and any run-scoped verdict belong to their own writers and are left alone.
  """
  conn.execute(
    "DELETE FROM verdicts WHERE run_id IS NULL AND model_id IS NOT NULL"
    " AND authority NOT LIKE 'gate math%'"
  )
  for v in entries:
    conn.execute(
      "INSERT INTO verdicts(run_id, model_id, mean, dim_means_json, flags_json, gates_json,"
      " summary, authority, decided_at) VALUES (?,?,?,?,?,?,?,?,?)",
      (
        None,
        v["model"],
        v["mean"],
        json.dumps({"C": v["culture"]}),
        json.dumps({"CULT+HALL": v["cult_hall"], "VAR": v["var"]}),
        json.dumps({"gate": v["gate"]}),
        v["note"],
        v["authority"],
        v["decided_at"],
      ),
    )


def ingest_decisions(conn: sqlite3.Connection, entries: list[Decision]) -> None:
  """Replace the ledger rows the export covers; the export is the source of truth.

  Matching on (subject, decision) left a contradictory twin whenever a decision was reworded —
  observed 2026-11-30 as two "DPO v2 verdict" rows asserting opposite causes.
  """
  for d in entries:
    conn.execute("DELETE FROM decisions WHERE subject=?", (d["subject"],))
    conn.execute(
      "INSERT INTO decisions(subject, decision, authority, evidence, decided_at)"
      " VALUES (?,?,?,?,?)",
      (
        d["subject"],
        d["decision"],
        d["authority"],
        "gate_report.md addendum; RUNLOG.md; Jev asks",
        d["decided_at"],
      ),
    )


def ingest(workspace: Path, data_dir: Path) -> dict[str, int]:
  """Ingest the workspace into data_dir/store/agathe.db; returns table counts."""
  reg = cast(Registry, json.loads((workspace / "registry.json").read_text(encoding="utf-8")))
  conn = registry.connect(data_dir)
  ingest_models(conn, reg["models"])
  ingest_runs(conn, reg)
  ingest_items(conn, reg["items"])
  ingest_transcripts(conn, workspace, reg)
  ingest_scores(conn, workspace)
  round1_verdicts(conn)
  ingest_round2(conn, reg["round2"])
  ingest_decisions(conn, reg["decisions"])
  conn.commit()
  tables = ("models", "runs", "items", "transcripts", "scores", "verdicts", "decisions")
  counts = {t: int(conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]) for t in tables}
  conn.close()
  return counts
