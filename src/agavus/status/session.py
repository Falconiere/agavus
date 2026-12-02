"""Read the GPU training-session snapshot that the run orchestrator writes for the dashboard.

The file is untrusted: every field is validated, unknown fields (and anything outside the GPU
allowlist) are dropped, and a missing or damaged file is a state the page explains, never an
exception.
"""

import json
import math
from datetime import datetime
from pathlib import Path
from typing import cast

SESSION = Path("lab/gpu-session/session.json")
NO_SESSION = "No training session yet"
RUN_STATES = ("running", "waiting", "complete", "failed")
STAGE_STATUSES = ("pending", "running", "done", "skipped", "failed")
# Stage key, default title and the plain-language "what and why" shown to the owner.
STAGES = (
  (
    "preflight",
    "Check local data",
    "We check on this Mac that the training files are complete and unchanged, so a broken file "
    "does not waste paid GPU time.",
  ),
  (
    "gpu",
    "Rent a GPU",
    "We rent a graphics card (GPU) in the cloud because training on the Mac would take about "
    "10 hours.",
  ),
  (
    "connect",
    "Connect to the box",
    "We open a secure connection to the rented machine (the box) and check that it answers.",
  ),
  ("upload", "Send the data", "We copy the training files to the box so it can read them."),
  ("setup", "Prepare the box", "We install the software the training needs on the box."),
  (
    "weights",
    "Load the starting model",
    "We load the pre-trained model (its weights) that we start from, so we only teach it our "
    "task instead of building a model from zero.",
  ),
  (
    "train",
    "Train the model",
    "The model reads our examples again and again and adjusts itself to make fewer mistakes. "
    "This is the long step; the progress bar below follows it.",
  ),
  (
    "fetch",
    "Download the result",
    "We copy the trained result (the adapter: a small file holding what the model learned) "
    "back to this Mac.",
  ),
  (
    "finish",
    "Wrap up",
    "We save the final report and shut down the rented GPU so it stops costing money.",
  ),
)
STAGE_KEYS = tuple(key for key, _, _ in STAGES)
TRAINING_NUMBERS = (
  "epoch",
  "loss",
  "validation_loss",
  "learning_rate",
  "seconds_per_step",
  "eta_seconds",
)
TEXT_LIMIT = 400
HISTORY_LIMIT = 1000
LOG_LIMIT = 300
LOG_SOURCES = ("mac", "gpu")
MAX_NUMBER = 10**15  # keeps every value exactly representable in the page's JavaScript


class _InvalidSessionError(ValueError):
  """The snapshot breaks the contract; the message names the field, never its value."""


def _text(value: object, name: str) -> str:
  if not isinstance(value, str):
    raise _InvalidSessionError(f"{name} must be text")
  return value[:TEXT_LIMIT]


def _maybe_text(value: object, name: str) -> str | None:
  return None if value is None else _text(value, name)


def _stamp(value: object, name: str) -> str:
  text = _text(value, name)
  try:
    datetime.fromisoformat(text)
  except ValueError as error:
    raise _InvalidSessionError(f"{name} must be an ISO timestamp") from error
  return text


def _maybe_stamp(value: object, name: str) -> str | None:
  return None if value is None else _stamp(value, name)


def _choice(value: object, name: str, allowed: tuple[str, ...]) -> str:
  text = _text(value, name)
  if text not in allowed:
    raise _InvalidSessionError(f"{name} is not one of the known values")
  return text


def _number(value: object, name: str) -> float | None:
  """A finite, non-negative JSON number (a bool is not one), or None when absent."""
  if value is None:
    return None
  if isinstance(value, bool) or not isinstance(value, int | float):
    raise _InvalidSessionError(f"{name} must be a number or null")
  if value < 0 or value > MAX_NUMBER or (isinstance(value, float) and not math.isfinite(value)):
    raise _InvalidSessionError(f"{name} must be a finite, non-negative number")
  return value


def _count(value: object, name: str) -> int:
  if type(value) is not int or not 0 <= value <= MAX_NUMBER:
    raise _InvalidSessionError(f"{name} must be a whole number")
  return value


def _mapping(value: object, name: str) -> dict[str, object]:
  if not isinstance(value, dict):
    raise _InvalidSessionError(f"{name} must be an object")
  return cast(dict[str, object], value)


def _stage(row: dict[str, object] | None, default: tuple[str, str, str]) -> dict[str, object]:
  """One stage as the page shows it; a stage the file omits is simply not started."""
  key, title, explanation = default
  status = "pending" if row is None else _choice(row.get("status"), "stage status", STAGE_STATUSES)
  row = row or {}
  return {
    "key": key,
    "title": _maybe_text(row.get("title"), "stage title") or title,
    "status": status,
    "detail": _maybe_text(row.get("detail"), "stage detail"),
    "started_at": _maybe_stamp(row.get("started_at"), "stage started_at"),
    "finished_at": _maybe_stamp(row.get("finished_at"), "stage finished_at"),
    "help": _maybe_text(row.get("help"), "stage help") or explanation,
  }


def _stages(value: object) -> list[dict[str, object]]:
  """All nine stages in canonical order; the file's own entries must be known, unique, ordered."""
  if not isinstance(value, list):
    raise _InvalidSessionError("stages must be a list")
  given: dict[str, dict[str, object]] = {}
  for entry in value:
    row = _mapping(entry, "stage")
    key = _choice(row.get("key"), "stage key", STAGE_KEYS)
    if key in given:
      raise _InvalidSessionError("stage keys must not repeat")
    given[key] = row
  if list(given) != [key for key in STAGE_KEYS if key in given]:
    raise _InvalidSessionError("stages must follow the canonical order")
  return [_stage(given.get(default[0]), default) for default in STAGES]


def _gpu(value: object) -> dict[str, object] | None:
  """Only the allowlisted display fields; host, ports, keys or tokens never get through."""
  if value is None:
    return None
  row = _mapping(value, "gpu")
  return {
    "label": _maybe_text(row.get("label"), "gpu label"),
    "price_per_hour_brl": _number(row.get("price_per_hour_brl"), "price_per_hour_brl"),
    "instance_status": _maybe_text(row.get("instance_status"), "instance_status"),
  }


def _cost(value: object) -> dict[str, object]:
  row = {} if value is None else _mapping(value, "cost")
  return {
    "charged_brl": _number(row.get("charged_brl"), "charged_brl"),
    "hours": _number(row.get("hours"), "hours"),
  }


def _history(value: object) -> list[dict[str, object]]:
  """The newest HISTORY_LIMIT chart points, ascending by step."""
  if value is None:
    return []
  if not isinstance(value, list):
    raise _InvalidSessionError("history must be a list")
  points: list[dict[str, object]] = []
  for entry in value[-HISTORY_LIMIT:]:
    row = _mapping(entry, "history point")
    points.append(
      {
        "step": _count(row.get("step"), "history step"),
        "loss": _number(row.get("loss"), "history loss"),
        "validation_loss": _number(row.get("validation_loss"), "history validation_loss"),
      }
    )
  return sorted(points, key=lambda point: cast(int, point["step"]))


def _log(value: object) -> list[dict[str, object]]:
  """The newest LOG_LIMIT live-log lines, oldest first, as the orchestrator wrote them."""
  if value is None:
    return []
  if not isinstance(value, list):
    raise _InvalidSessionError("log must be a list")
  lines: list[dict[str, object]] = []
  for entry in value[-LOG_LIMIT:]:
    row = _mapping(entry, "log line")
    lines.append(
      {
        "at": _stamp(row.get("at"), "log time"),
        "source": _choice(row.get("source"), "log source", LOG_SOURCES),
        "text": _text(row.get("text"), "log text"),
      }
    )
  return lines


def _training(value: object) -> dict[str, object] | None:
  if value is None:
    return None
  row = _mapping(value, "training")
  step = _count(row.get("step"), "step")
  total = _count(row.get("total_steps"), "total_steps")
  if step > total:
    raise _InvalidSessionError("step is past total_steps")
  numbers = {name: _number(row.get(name), name) for name in TRAINING_NUMBERS}
  return {"step": step, "total_steps": total, **numbers, "history": _history(row.get("history"))}


def _parse(values: dict[str, object]) -> dict[str, object]:
  """The strictly validated session; `gpu`, `cost`, `training` and `log` may be absent or null."""
  return {
    "run": _text(values.get("run"), "run"),
    "updated_at": _stamp(values.get("updated_at"), "updated_at"),
    "state": _choice(values.get("state"), "state", RUN_STATES),
    "stage": _choice(values.get("stage"), "stage", STAGE_KEYS),
    "message": _text(values.get("message"), "message"),
    "stages": _stages(values.get("stages")),
    "gpu": _gpu(values.get("gpu")),
    "cost": _cost(values.get("cost")),
    "training": _training(values.get("training")),
    "log": _log(values.get("log")),
  }


def session(data: Path) -> dict[str, object]:
  """Read the optional atomic GPU-session snapshot; absence or damage is a state, not an error."""
  path = data / SESSION
  if not path.is_file():
    return {"state": "empty", "reason": NO_SESSION}
  try:
    document = json.loads(path.read_text(encoding="utf-8"))
  except (OSError, ValueError, RecursionError):
    return {"state": "invalid", "reason": "The session file could not be read"}
  try:
    return {"state": "ready", "session": _parse(_mapping(document, "session"))}
  except _InvalidSessionError as error:
    return {"state": "invalid", "reason": f"The session file is not valid: {error}"}
