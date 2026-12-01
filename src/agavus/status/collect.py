"""GPU Brasil machine listing behind the status dashboard; it returns a frozen result, never raises.

Only the allow-listed display fields survive (see `Instance`); keys, hosts and tokens never do.
"""

import json
import subprocess
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass

GPU_INSTANCES = "https://gpubrasil.com.br/api/instances"
# The API key lives only in the owner's fish environment; curl reads the header from stdin.
_BEARER = 'printf "Authorization: Bearer %s" $GPUBRASIL_API_KEY | curl -fsS -H @- '
LIST_INSTANCES = _BEARER + f'"{GPU_INSTANCES}"'


class UnavailableError(Exception):
  """An expected, explainable gap (tool missing, key unset); its text is the reason."""


@dataclass(frozen=True)
class Instance:
  """The allow-listed GPU Brasil instance fields; nothing else is ever kept."""

  name: str
  status: str
  gpu_model_label: str
  price_per_hour_brl: float | None
  daily_stopped_brl: float | None
  deleting: bool
  error_message: str | None


@dataclass(frozen=True)
class Gpu:
  """GPU Brasil instances, or `available=False` with a short reason."""

  available: bool = False
  reason: str = ""
  instances: tuple[Instance, ...] = ()


def _reason(error: Exception) -> str:
  """A short, single-line description of a collector failure."""
  if isinstance(error, UnavailableError):
    return str(error)
  text = f"{type(error).__name__}: {error}"
  return " ".join(text.split())[:300]


def _guarded[T](build: Callable[[], T], failed: Callable[[str], T]) -> T:
  """Run one collector; any failure becomes its result's error instead of an exception."""
  try:
    return build()
  except Exception as error:  # a broken source must degrade one panel, never the page
    return failed(_reason(error))


def _call(command: list[str], timeout: float, what: str) -> subprocess.CompletedProcess[str]:
  """Run an external tool (an argument list, never a shell string); gaps become reasons."""
  try:
    return subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
  except FileNotFoundError as error:
    raise UnavailableError(f"{command[0]} not found") from error
  except subprocess.TimeoutExpired as error:
    raise UnavailableError(f"{what} timed out") from error


def _mapping(value: object) -> dict[str, object]:
  if not isinstance(value, dict):
    raise ValueError("expected a JSON object")
  return {str(key): item for key, item in value.items()}


def _text(value: object) -> str:
  return "" if value is None else str(value)


def _number(value: object) -> float | None:
  """A float from a JSON number or numeric string, else None."""
  if isinstance(value, bool) or not isinstance(value, int | float | str):
    return None
  with suppress(ValueError):
    return float(value)
  return None


def _fetch(script: str, *arguments: str) -> dict[str, object]:
  """GPU Brasil JSON through the owner's fish key wrapper; stderr is never kept."""
  done = _call(["fish", "-ic", script, *arguments], 30, "GPU Brasil request")
  if done.returncode != 0:
    raise UnavailableError(f"GPU Brasil request failed (exit {done.returncode}); key set?")
  body = done.stdout
  start = body.find("{")  # interactive fish config may print before the JSON body
  try:
    data = _load_text(body[start:])
  except ValueError as error:
    raise UnavailableError("GPU Brasil returned no JSON object") from error
  if not isinstance(data, dict):
    raise UnavailableError("GPU Brasil returned unexpected JSON")
  return _mapping(data)


def _load_text(text: str) -> object:
  data: object = json.loads(text)
  return data


def _instance(row: dict[str, object]) -> Instance:
  """Only the allow-listed fields; credentials and connection data are dropped here."""
  message = _text(row.get("error_message"))
  return Instance(
    name=_text(row.get("name")),
    status=_text(row.get("status")),
    gpu_model_label=_text(row.get("gpu_model_label")),
    price_per_hour_brl=_number(row.get("price_per_hour_brl")),
    daily_stopped_brl=_number(row.get("daily_stopped_brl")),
    deleting=row.get("deleting") is True,
    error_message=message or None,
  )


def _gpu() -> Gpu:
  rows = _fetch(LIST_INSTANCES).get("data")
  if not isinstance(rows, list):
    raise UnavailableError("GPU Brasil JSON has no data list")
  return Gpu(available=True, instances=tuple(_instance(_mapping(row)) for row in rows))


def gpu() -> Gpu:
  """GPU Brasil instances reduced to the fields the dashboard may show (slow)."""
  return _guarded(_gpu, lambda reason: Gpu(reason=reason))
