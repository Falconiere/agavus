"""Content-addressed, reviewed training dialogues inside the private Agathe store."""

import hashlib
import json
import re
import sqlite3
import unicodedata
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from agavus.corpus.anonymize import contains_personal_data
from agavus.corpus.statutes import STATUTES
from agavus.store.registry import connect

MAX_SCORE = 5
MIN_ACCEPTED_SCORE = 4
TARGET_BYTES = 1_000_000_000
SCHEMA = """
CREATE TABLE IF NOT EXISTS dialogue_pool (
  digest TEXT PRIMARY KEY, prompt_hash TEXT NOT NULL UNIQUE, turns TEXT NOT NULL,
  source TEXT NOT NULL, provenance TEXT NOT NULL, scores_json TEXT NOT NULL,
  accepted INTEGER NOT NULL, bytes INTEGER NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS dialogue_pool_stats (
  id INTEGER PRIMARY KEY CHECK(id=1), accepted INTEGER NOT NULL DEFAULT 0,
  reviewed INTEGER NOT NULL DEFAULT 0, duplicates INTEGER NOT NULL DEFAULT 0,
  bytes INTEGER NOT NULL DEFAULT 0, updated_at TEXT
);
INSERT OR IGNORE INTO dialogue_pool_stats(id) VALUES(1);
CREATE TABLE IF NOT EXISTS dialogue_pool_events (
  provenance TEXT PRIMARY KEY, digest TEXT NOT NULL, result TEXT NOT NULL
);
"""


@dataclass(frozen=True)
class Review:
  """The independent judge identity, rubric decision, and evidence."""

  model: str
  effort: str
  fluency: int
  adequacy: int
  supported: bool
  reason: str

  def __post_init__(self) -> None:
    if (
      not self.model
      or not self.reason.strip()
      or type(self.supported) is not bool
      or any(type(n) is not int or not 1 <= n <= MAX_SCORE for n in (self.fluency, self.adequacy))
    ):
      raise ValueError("invalid dialogue review")

  @property
  def passed(self) -> bool:
    return self.supported and min(self.fluency, self.adequacy) >= MIN_ACCEPTED_SCORE


@dataclass(frozen=True)
class Dialogue:
  turns: tuple[tuple[str, str], ...]
  source: str
  provenance: str
  license: str
  reviews: dict[str, Review]


def _hash(value: object) -> str:
  payload = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()
  return hashlib.sha256(payload).hexdigest()


def _key(turns: tuple[tuple[str, str], ...]) -> tuple[str, str]:
  normalized = [
    (role, " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())))
    for role, text in turns
  ]
  return _hash(normalized), _hash([text for role, text in normalized if role == "user"])


def _connection(data: Path) -> sqlite3.Connection:
  conn = connect(data)
  conn.executescript(SCHEMA)
  return conn


def seen(conn: sqlite3.Connection, turns: tuple[tuple[str, str], ...]) -> bool:
  """Look up content or the complete sequence of user prompts through unique indexes."""
  return (
    conn.execute(
      "SELECT 1 FROM dialogue_pool WHERE digest=? OR prompt_hash=?", _key(turns)
    ).fetchone()
    is not None
  )


def admit(data: Path, dialogue: Dialogue, target_bytes: int = TARGET_BYTES) -> str:
  """Atomically count only accepted UTF-8 text. A retried event changes no counters."""
  turns = dialogue.turns
  if (
    not turns
    or len(turns) % 2
    or not dialogue.source
    or not dialogue.provenance
    or not dialogue.license
    or any(
      role != ("user", "assistant")[i % 2] or not text.strip()
      for i, (role, text) in enumerate(turns)
    )
  ):
    raise ValueError("missing dialogue turns or provenance")
  origin, separator, suffix = dialogue.provenance.partition(", art. ")
  # Planalto embeds a year range in registered URLs. Scan the citation suffix and every turn.
  scanned_origin = (
    suffix if separator and any(origin == law.url for law in STATUTES) else dialogue.provenance
  )
  payload = "\n".join((scanned_origin, *(text for _, text in turns)))
  if contains_personal_data(payload):
    return "filtered"
  judge = dialogue.reviews.get("Claude")
  if judge is None or judge.model != "claude-opus-5-5" or judge.effort != "high":
    raise ValueError("missing requested Claude review")
  if any(contains_personal_data(review.reason) for review in dialogue.reviews.values()):
    return "filtered"
  digest, prompts = _key(turns)
  when = datetime.now(UTC).isoformat()
  with closing(_connection(data)) as conn, conn:
    conn.execute("BEGIN IMMEDIATE")
    prior = conn.execute(
      "SELECT digest,result FROM dialogue_pool_events WHERE provenance=?", (dialogue.provenance,)
    ).fetchone()
    if prior is not None:
      if prior[0] != digest:
        raise ValueError("conflicting generated dialogue at the same origin")
      return str(prior[1])
    if (
      conn.execute("SELECT bytes FROM dialogue_pool_stats WHERE id=1").fetchone()[0] >= target_bytes
    ):
      return "full"
    if seen(conn, turns):
      outcome = "duplicate"
      conn.execute("UPDATE dialogue_pool_stats SET duplicates=duplicates+1, updated_at=?", (when,))
    else:
      accepted = all(review.passed for review in dialogue.reviews.values())
      size = sum(len(text.encode()) for _, text in turns) if accepted else 0
      scores = {name: asdict(review) for name, review in dialogue.reviews.items()}
      source = json.dumps({"teacher": dialogue.source, "license": dialogue.license})
      conn.execute(
        "INSERT INTO dialogue_pool VALUES(?,?,?,?,?,?,?,?,?)",
        (
          digest,
          prompts,
          json.dumps(turns, ensure_ascii=False),
          source,
          dialogue.provenance,
          json.dumps(scores, ensure_ascii=False),
          accepted,
          size,
          when,
        ),
      )
      conn.execute(
        "UPDATE dialogue_pool_stats SET accepted=accepted+?, reviewed=reviewed+1, "
        "bytes=bytes+?, updated_at=? WHERE id=1",
        (accepted, size, when),
      )
      outcome = "accepted" if accepted else "rejected"
    conn.execute(
      "INSERT INTO dialogue_pool_events VALUES(?,?,?)", (dialogue.provenance, digest, outcome)
    )
    return outcome


def snapshot(data: Path, target_bytes: int = TARGET_BYTES) -> dict[str, int | str | None]:
  """Read the persisted counters in constant time."""
  with closing(_connection(data)) as conn:
    row = conn.execute(
      "SELECT accepted,reviewed,duplicates,bytes,updated_at FROM dialogue_pool_stats WHERE id=1"
    ).fetchone()
  return {
    "accepted": row[0],
    "reviewed": row[1],
    "duplicates": row[2],
    "bytes": row[3],
    "updated_at": row[4],
    "target_bytes": target_bytes,
  }
