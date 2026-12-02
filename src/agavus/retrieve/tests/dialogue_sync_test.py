"""The dialogue sync mirrors accepted pool dialogues and leaves other examples alone."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

from agavus.retrieve.dialogue_sync import sync_dialogues
from agavus.retrieve.research import FOLDER, Passage, open_table, put
from agavus.retrieve.tests.research_test import AxisEncoder
from agavus.store.dialogue_pool import SCHEMA

LICENSE = json.dumps({"license": "Synthetic output; public statute"})


def _pool(data: Path, rows: list[tuple[str, int]]) -> None:
  (data / "store").mkdir(parents=True, exist_ok=True)
  with closing(sqlite3.connect(data / "store/agathe.db")) as db, db:
    db.executescript(SCHEMA)
    db.execute("DELETE FROM dialogue_pool")
    for digest, accepted in rows:
      turns = json.dumps([["user", f"medida {digest[:4]}?"], ["assistant", "Lei 11.340, art. 22."]])
      db.execute(
        "INSERT INTO dialogue_pool VALUES (?, ?, ?, ?, ?, '{}', ?, 1, '2026-12-02')",
        (digest, f"p{digest}", turns, LICENSE, f"synthetic:{digest[:4]}", accepted),
      )


def _roots(data: Path) -> set[str]:
  table = open_table(data / FOLDER)
  return {str(row["root"]) for row in table.search().where("kind = 'example'").to_list()}


def test_accepted_dialogues_are_added_and_revoked_ones_removed(tmp_path: Path) -> None:
  first, second, third = "a" * 64, "b" * 64, "c" * 64
  encoder = AxisEncoder()
  table = open_table(tmp_path / FOLDER)
  unrelated = Passage("example", f"seed · synthetic:passage · {'d' * 64}", "medida", "lab")
  legacy = Passage("example", f"synthetic:aaaa · {first} · 1", "medida antiga", "pool")
  put(table, encoder, (unrelated, legacy))
  _pool(tmp_path, [(first, 1), (second, 1), (third, 0)])

  assert sync_dialogues(tmp_path, encoder) == (2, 1)  # the legacy row is replaced
  assert _roots(tmp_path) == {
    unrelated.origin,
    f"synthetic:aaaa · {first}",
    f"synthetic:bbbb · {second}",
  }
  assert sync_dialogues(tmp_path, encoder) == (0, 0)  # a rerun changes nothing

  _pool(tmp_path, [(first, 1), (second, 0)])
  assert sync_dialogues(tmp_path, encoder) == (0, 1)
  assert _roots(tmp_path) == {unrelated.origin, f"synthetic:aaaa · {first}"}
