"""Teacher, student and migration progress records, published atomically for observers."""

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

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
