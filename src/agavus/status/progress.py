"""Local teacher and student activity and verified database cutovers for the dashboard."""

import json
import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import cast

from agavus.status.collect import store_busy

EVENTS = Path("lab/distill/status")


@dataclass(frozen=True)
class Activity:
  stage: str
  detail: str
  done: int
  total: int
  accepted: int | None = None


def record(data: Path, task: str, activity: Activity) -> None:
  """Publish the last completed event atomically, separately for teacher and student."""
  folder = data / EVENTS
  folder.mkdir(parents=True, exist_ok=True)
  document = asdict(activity) | {"updated": datetime.now(UTC).isoformat(timespec="seconds")}
  with NamedTemporaryFile(mode="w", dir=folder, delete=False, encoding="utf-8") as stream:
    json.dump(document, stream, ensure_ascii=False)
  Path(stream.name).replace(folder / f"{task}.json")


def _scored(db: sqlite3.Connection, tables: set[str]) -> list[dict[str, object]]:
  if not {"distillation_runs", "distillation_rows"} <= tables:
    return []
  rows = db.execute(
    "SELECT row.item_id, row.area, row.review_json, row.judge_models_json"
    " FROM distillation_rows row JOIN distillation_runs run ON row.run_id=run.run_id"
    " WHERE row.review_json IS NOT NULL ORDER BY run.store_run_id DESC, row.item_id LIMIT 12"
  )
  found = []
  for item_id, area, review, models in rows:
    try:
      scores = cast(dict[str, object], json.loads(str(review)))
      judges = json.loads(str(models))
      if (
        type(scores.get("fluency")) is not int
        or type(scores.get("adequacy")) is not int
        or not isinstance(judges, list)
        or any(not isinstance(model, str) for model in judges)
      ):
        continue
      found.append(
        {
          "id": str(item_id),
          "area": str(area),
          "judge_models": judges,
          "fluency": scores["fluency"],
          "adequacy": scores["adequacy"],
        }
      )
    except (AttributeError, TypeError, ValueError):
      continue
  return found


def pipeline(data: Path) -> dict[str, object]:
  """Return status metadata only; polling never creates a database or reads training text."""
  events = {}
  for task in ("teacher", "student", "migration"):
    path = data / EVENTS / f"{task}.json"
    if path.is_file():
      try:
        events[task] = json.loads(path.read_bytes())
      except (OSError, ValueError):
        events[task] = {"stage": "Unreadable progress record"}
  legacy = {"corpus": "processed/corpus.db", "planalto": "lab/text/planalto/search.db"}
  migrated: set[str] = set()
  journals = 0
  scored: list[dict[str, object]] = []
  error = ""
  busy = False
  store = data / "store/agathe.db"
  if store.is_file():
    try:
      with closing(
        sqlite3.connect(f"{store.resolve().as_uri()}?mode=ro", uri=True, timeout=0.2)
      ) as db:
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "live_migrations" in tables:
          migrated = {row[0] for row in db.execute("SELECT source FROM live_migrations")}
          migrated &= {k for k, t in (("corpus", "texts"), ("planalto", "articles")) if t in tables}
        if "journal_sources" in tables:
          journals = db.execute("SELECT COUNT(*) FROM journal_sources").fetchone()[0]
        scored = _scored(db, tables)
    except sqlite3.Error as failure:
      busy = store_busy(failure)
      error = "" if busy else "Store temporarily unavailable"
  databases = {
    name: {"verified": name in migrated, "legacy_present": (data / rel).is_file()}
    for name, rel in legacy.items()
  }
  return {
    "events": events,
    "databases": databases,
    "journals": journals,
    "scored": scored,
    "busy": busy,
    "migration_error": error,
  }
