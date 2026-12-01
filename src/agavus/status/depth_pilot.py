"""Short-lived reads of the local Agathe depth-pilot benchmark snapshots."""

import json
import math
import re
from collections.abc import Callable
from pathlib import Path
from typing import cast

PILOT = Path("lab/depth-pilot")
ACTIVITY = PILOT / "activity.json"
TRAINING = PILOT / "training.json"
TRAINING_QUALITY = PILOT / "training-quality.json"
DIALOGUE_PROGRESS = PILOT / "dialogue-progress.json"
PILOT_CANDIDATES = ("two-million", "one-million", "wide", "deep")
PARAMS = re.compile(r"params-(\d+)m")
SUMMARY = PILOT / "summary.json"
PILOT_FIELDS = (
  "candidate",
  "layers",
  "width",
  "hidden",
  "heads",
  "kv_heads",
  "parameters",
  "stage",
  "processed_tokens",
  "tokens_per_second",
  "peak_memory_bytes",
  "validation_loss",
  "checkpoint",
  "updated_at",
)
PILOT_NUMBERS = {
  "layers",
  "width",
  "hidden",
  "heads",
  "kv_heads",
  "parameters",
  "processed_tokens",
  "peak_memory_bytes",
}
PILOT_OPTIONAL_NUMBERS = {"tokens_per_second", "validation_loss", "target_tokens"}
TRAINING_STAGES = {"initializing", "training", "evaluating", "complete", "failed"}
TRAINING_REQUIRED = (
  "run",
  "stage",
  "step",
  "total_steps",
  "seconds_per_step",
  "validation_loss",
  "updated_at",
)
TRAINING_OPTIONAL_NUMBERS = ("fluency_score", "adequacy_score")
TRAINING_OPTIONAL_TEXT = ("judge", "reviewed_run", "legal_run", "capability_summary")
TRAINING_OPTIONAL_INTEGERS = ("legal_solved", "legal_total")


def _number(value: object) -> bool:
  """Whether a JSON metric is finite and non-boolean."""
  return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _validated_record(document: object, expected: str) -> dict[str, object]:
  """Return a trusted dashboard record, or a candidate-local validation error."""
  if not isinstance(document, dict) or any(field not in document for field in PILOT_FIELDS):
    return {"candidate": expected, "error": "Incomplete snapshot"}
  values = cast(dict[str, object], document)
  if values["candidate"] != expected or any(not _number(values[field]) for field in PILOT_NUMBERS):
    return {"candidate": expected, "error": "Invalid snapshot"}
  if not all(isinstance(values[field], str) for field in ("stage", "checkpoint", "updated_at")):
    return {"candidate": expected, "error": "Invalid snapshot"}
  if any(
    values.get(field) is not None and not _number(values.get(field))
    for field in PILOT_OPTIONAL_NUMBERS
  ):
    return {"candidate": expected, "error": "Invalid snapshot"}
  return {field: values[field] for field in PILOT_FIELDS} | {
    "target_tokens": values.get("target_tokens"),
    "previous_tokens": values.get("previous_tokens", 0),
    "training_seconds": values.get("training_seconds"),
    "optimizer_steps": values.get("optimizer_steps"),
  }


def _pilot_record(path: Path, expected: str) -> dict[str, object]:
  """Read one completed atomic pilot snapshot without retaining a file handle."""
  if not path.is_file():
    return {"candidate": expected, "error": "Awaiting snapshot"}
  try:
    document = json.loads(path.read_text(encoding="utf-8"))
  except (OSError, ValueError):
    return {"candidate": expected, "error": "Unreadable snapshot"}
  return _validated_record(document, expected)


def _summary(data: Path) -> dict[str, object] | None:
  """Read the optional compact measured-results summary without breaking live records."""
  path = data / SUMMARY
  if not path.is_file():
    return None
  try:
    document = json.loads(path.read_text(encoding="utf-8"))
  except (OSError, ValueError):
    return {"error": "Unreadable summary"}
  if not isinstance(document, dict):
    return {"error": "Invalid summary"}
  return cast(dict[str, object], document)


def pilot(data: Path) -> dict[str, object]:
  """Read both benchmark snapshots afresh so polling observes completed replacements."""
  return {
    "records": [
      _pilot_record(data / PILOT / candidate / "progress.json", candidate)
      for candidate in _candidates(data)
    ],
    "summary": _summary(data),
  }


def _candidates(data: Path) -> tuple[str, ...]:
  """Discover parameter milestones as they arrive, ahead of retained historical runs."""
  folders = (data / PILOT).glob("params-*m")
  stages = [path.name for path in folders if path.is_dir() and PARAMS.fullmatch(path.name)]
  stages.sort(key=lambda name: int(name.removeprefix("params-").removesuffix("m")), reverse=True)
  return (*stages, *PILOT_CANDIDATES)


def activity(data: Path) -> dict[str, str | None]:
  """Read optional current-work metadata without coupling it to a candidate snapshot."""
  path = data / ACTIVITY
  if not path.is_file():
    return {"stage": "Awaiting activity", "detail": "", "updated_at": None}
  try:
    document = json.loads(path.read_text(encoding="utf-8"))
  except (OSError, ValueError):
    return {"stage": "Unreadable activity", "detail": "", "updated_at": None}
  if not isinstance(document, dict):
    return {"stage": "Invalid activity", "detail": "", "updated_at": None}
  values = cast(dict[str, object], document)
  if not all(isinstance(values.get(field), str) for field in ("stage", "detail", "updated_at")):
    return {"stage": "Invalid activity", "detail": "", "updated_at": None}
  return {
    "stage": str(values["stage"]),
    "detail": str(values["detail"]),
    "updated_at": str(values["updated_at"]),
  }


def training(data: Path) -> dict[str, object]:
  """Read the optional atomic fluency-training snapshot without touching its producer."""
  record = _heartbeat(data / TRAINING, "training", _valid_training, TRAINING_REQUIRED)
  if record["state"] == "ready":
    record.update(_quality(data))
  coverage = data / PILOT / "research-index.json"
  if coverage.is_file():
    fields = (
      "statutes",
      "publications",
      "validation",
      "asr",
      "examples",
      "reference",
      "court_documents",
      "web_documents",
      "updated_at",
    )
    record["research_index"] = _heartbeat(
      coverage,
      "research index",
      lambda row: (
        isinstance(row.get("updated_at"), str)
        and all(_nonnegative_integer(row.get(field)) for field in fields[:-1])
      ),
      fields,
    )
  return record


def dialogue_progress(data: Path) -> dict[str, object]:
  """Read the independent reviewed-dialogue heartbeat without polling any database."""
  fields = (
    "accepted",
    "reviewed",
    "duplicates",
    "bytes",
    "target_bytes",
    "updated_at",
    "stage",
    "review_batch",
    "reviewers",
  )
  return _heartbeat(data / DIALOGUE_PROGRESS, "dialogue review", _valid_dialogue, fields)


def _heartbeat(
  path: Path, label: str, validator: Callable[[dict[str, object]], bool], fields: tuple[str, ...]
) -> dict[str, object]:
  """Read one atomic progress record, reporting absence or corruption without an exception."""
  if not path.is_file():
    return {"state": "empty", "error": f"Awaiting {label} snapshot"}
  try:
    document = json.loads(path.read_text(encoding="utf-8"))
  except (OSError, ValueError):
    return {"state": "invalid", "error": f"Unreadable {label} snapshot"}
  if not isinstance(document, dict):
    return {"state": "invalid", "error": f"Invalid {label} snapshot"}
  values = cast(dict[str, object], document)
  if not validator(values):
    return {"state": "invalid", "error": f"Invalid {label} snapshot"}
  return {"state": "ready"} | {field: values.get(field) for field in fields}


def _valid_dialogue(values: dict[str, object]) -> bool:
  """Accept reviewed counts and a final whole-dialogue byte overrun at completion."""
  counts = ("accepted", "reviewed", "duplicates", "bytes", "target_bytes")
  if not all(_nonnegative_integer(values.get(field)) for field in counts):
    return False
  if not isinstance(values.get("updated_at"), str) or not isinstance(values.get("stage"), str):
    return False
  review_batch, reviewers = values.get("review_batch"), values.get("reviewers")
  if (review_batch is None) != (reviewers is None):
    return False
  if review_batch is not None and (
    not isinstance(review_batch, str) or not _valid_reviewers(reviewers)
  ):
    return False
  return cast(int, values["bytes"]) <= cast(int, values["target_bytes"]) or values["stage"] in {
    "complete",
    "failed",
  }


def _valid_reviewers(value: object) -> bool:
  """Validate one latest completed reviewer batch without treating it as cumulative evidence."""
  return isinstance(value, list) and all(_valid_reviewer(row) for row in value)


def _valid_reviewer(row: object) -> bool:
  """Validate one model's scores from the single most recently completed review batch."""
  required = {"model", "reviewed", "mean_fluency", "mean_adequacy", "supported"}
  if not isinstance(row, dict) or set(row) != required:
    return False
  values = cast(dict[str, object], row)
  return (
    isinstance(values["model"], str)
    and bool(values["model"])
    and _nonnegative_integer(values["reviewed"])
    and _nonnegative_integer(values["supported"])
    and _number(values["mean_fluency"])
    and _number(values["mean_adequacy"])
    and cast(int, values["supported"]) <= cast(int, values["reviewed"])
  )


def _valid_training(values: dict[str, object]) -> bool:
  """Accept required progress and optional research measurements, never fabricated values."""
  if any(field not in values for field in TRAINING_REQUIRED):
    return False
  if not all(isinstance(values[field], str) for field in ("run", "stage", "updated_at")):
    return False
  if values["stage"] not in TRAINING_STAGES:
    return False
  if any(not _nonnegative_integer(values[field]) for field in ("step", "total_steps")):
    return False
  step = cast(int, values["step"])
  total = cast(int, values["total_steps"])
  if step > total or (total == 0 and values["stage"] not in {"initializing", "failed"}):
    return False
  return (values["seconds_per_step"] is None or _number(values["seconds_per_step"])) and (
    values["validation_loss"] is None or _number(values["validation_loss"])
  )


def _training_fields() -> tuple[str, ...]:
  """The public record fields, preserving nullable optional measurements."""
  return (
    TRAINING_REQUIRED
    + TRAINING_OPTIONAL_NUMBERS
    + TRAINING_OPTIONAL_TEXT
    + TRAINING_OPTIONAL_INTEGERS
  )


def _quality(data: Path) -> dict[str, object]:
  """Read optional checkpoint-bound quality evidence independently of the progress heartbeat."""
  empty: dict[str, object] = {
    field: None for field in _training_fields() if field not in TRAINING_REQUIRED
  }
  path = data / TRAINING_QUALITY
  if not path.is_file():
    return empty
  try:
    document = json.loads(path.read_text(encoding="utf-8"))
  except (OSError, ValueError):
    return empty | {"quality_error": "Unreadable training-quality snapshot"}
  if not isinstance(document, dict):
    return empty | {"quality_error": "Invalid training-quality snapshot"}
  values = cast(dict[str, object], document)
  if not _valid_quality(values):
    return empty | {"quality_error": "Invalid training-quality snapshot"}
  return empty | {field: values.get(field) for field in empty}


def _valid_quality(values: dict[str, object]) -> bool:
  """Validate only fields a quality producer may own, leaving absent measures unknown."""
  permitted = set(_training_fields()) - set(TRAINING_REQUIRED)
  if not set(values) <= permitted:
    return False
  if any(
    values.get(field) is not None and not _number(values.get(field))
    for field in TRAINING_OPTIONAL_NUMBERS
  ):
    return False
  if any(
    values.get(field) is not None and not isinstance(values.get(field), str)
    for field in TRAINING_OPTIONAL_TEXT
  ):
    return False
  return all(
    values.get(field) is None or _nonnegative_integer(values.get(field))
    for field in TRAINING_OPTIONAL_INTEGERS
  )


def _nonnegative_integer(value: object) -> bool:
  """Accept an integer metric without admitting bool or a fractional JSON number."""
  return type(value) is int and value >= 0
