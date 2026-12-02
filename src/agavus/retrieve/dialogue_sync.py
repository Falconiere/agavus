"""Mirror the dialogue pool's accepted legal dialogues into the research index as `example`s.

A reviewed dialogue (`dialogue_pool.accepted = 1`, licensed from statute text) becomes one
passage cited as `<provenance> · <digest>`; the index splits it like any other passage. A
dialogue that loses its acceptance is removed, and so are rows an earlier sync wrote for any
pool dialogue under another citation. Example rows from other sources are never touched.
"""

import json
import re
from contextlib import closing
from itertools import batched
from pathlib import Path

from agavus.corpus.anonymize import contains_personal_data
from agavus.retrieve import research
from agavus.retrieve.encoder import IndexEncoder
from agavus.retrieve.research import Passage, quoted

ACCEPTED = "accepted = 1 AND json_extract(source, '$.license') LIKE '%statute%'"
LABEL = "fonte:dialogue-pool"
DIGEST = re.compile(r"\b[0-9a-f]{64}\b")


def _pool(data: Path) -> tuple[dict[str, Passage], set[str]]:
  """Wanted passages by citation, and every digest the pool holds (accepted or not)."""
  with closing(research.read_store(data)) as db:
    rows = db.execute(
      f"SELECT digest, turns, source, provenance, {ACCEPTED} FROM dialogue_pool"
    ).fetchall()
  wanted: dict[str, Passage] = {}
  for digest, turns, source, provenance, accepted in rows:
    text = "\n".join(f"{role}: {value}" for role, value in json.loads(turns))
    if accepted and text.strip() and not contains_personal_data(text):
      origin = f"{provenance} · {digest}"
      credit = str(json.loads(source)["license"])
      wanted[origin] = Passage("example", origin, text, credit, (LABEL,))
  return wanted, {str(row[0]) for row in rows}


def sync_dialogues(data: Path, encoder: IndexEncoder) -> tuple[int, int]:
  """Embed newly accepted dialogues and drop revoked ones; returns (added, removed)."""
  wanted, digests = _pool(data)
  with research.writable(data, encoder) as table:
    rows = table.search().where("kind = 'example'").select(["root"]).limit(10_000_000).to_list()
    held = {str(row["root"]) for row in rows}
    stale = [
      root
      for root in held
      if root not in wanted and any(d in digests for d in DIGEST.findall(root))
    ]
    for group in batched(stale, 200):
      table.delete(f"kind = 'example' AND root IN ({', '.join(map(quoted, group))})")
    fresh = [passage for origin, passage in wanted.items() if origin not in held]
    for batch in batched(fresh, 32):
      research.put(table, encoder, batch)
  return len(fresh), len(stale)
