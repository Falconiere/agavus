"""Pure collectors behind the status dashboard; each returns a frozen result, never raises."""

import csv
import json
import re
import sqlite3
import subprocess
from collections.abc import Callable
from contextlib import closing, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

STORE_TABLES = (
  "models",
  "runs",
  "run_models",
  "items",
  "transcripts",
  "scores",
  "verdicts",
  "decisions",
  "knowledge",
)
# Owner-native summaries start with "user". Testing for the substring "native" instead misreads
# the judge cross-check, whose authority reads "... (cross-check; native authoritative)".
USER_AUTHORITY = "user"
# The judge cross-check authority names itself; used to label a gate's source.
JUDGE_AUTHORITY = "judge"
# A probe verdict only counts when it ran under the corrected metric; earlier ones are void.
CURRENT_METRIC = "autojunk=false"
OPEN_ITEM = "- [ ]"
MAX_OPEN_ITEMS = 14
NO_TMUX_SERVER = ("no server running", "error connecting")
GPU_INSTANCES = "https://gpubrasil.com.br/api/instances"
# The API key lives only in the owner's fish environment; curl reads the header from stdin.
_BEARER = 'printf "Authorization: Bearer %s" $GPUBRASIL_API_KEY | curl -fsS -H @- '
LIST_INSTANCES = _BEARER + f'"{GPU_INSTANCES}"'
# The instance URL reaches fish as $argv[1]; no API value is ever spliced into the script.
SHOW_INSTANCE = _BEARER + '"$argv[1]"'
SSH_OPTIONS = (
  "-o",
  "IdentitiesOnly=yes",
  "-o",
  "BatchMode=yes",
  "-o",
  "StrictHostKeyChecking=accept-new",
  "-o",
  "ConnectTimeout=10",
)
BOX_REMOTE = "tail -n 25 /workspace/local/session.log; cat /workspace/disco.estado"
STAGE_PREFIX = "=== stage"
SSH_FAILURE = 255
MAX_PORT = 65535
SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,62}")
SAFE_USER = re.compile(r"[a-z_][a-z0-9_-]{0,31}")
SAFE_HOST = re.compile(r"[A-Za-z0-9][A-Za-z0-9.-]{0,252}")
LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
EMPHASIS = re.compile(r"\*\*|__|`")


class UnavailableError(Exception):
  """An expected, explainable gap (tool missing, key unset, no box); its text is the reason."""


@dataclass(frozen=True)
class Repository:
  """Branch, distance to upstream, dirty file count and the last five commit subjects."""

  branch: str = ""
  ahead: int = 0
  behind: int = 0
  dirty: int = 0
  subjects: tuple[str, ...] = ()
  error: str | None = None


@dataclass(frozen=True)
class Store:
  """Row counts per table (None when absent) and the newest decision/transcript stamps."""

  counts: dict[str, int | None] = field(default_factory=dict)
  newest_decision: str | None = None
  newest_transcript: str | None = None
  busy: bool = False
  error: str | None = None


@dataclass(frozen=True)
class Candidate:
  """One fluency candidate: judge cross-check beside the owner's native coverage."""

  blind: str
  model_id: str = ""
  name: str = ""
  judge_mean: float | None = None
  judge_culture: float | None = None
  gate: str = ""
  native_scored: int = 0
  native_rows: int = 0
  native_verdict: bool = False
  gate_source: str = ""


@dataclass(frozen=True)
class Candidates:
  """Candidate rows sorted by blind letter; `error` lists any unreadable source file."""

  rows: tuple[Candidate, ...] = ()
  error: str | None = None


@dataclass(frozen=True)
class Probe:
  """One memorization probe log, normalized across the old and new shapes."""

  file: str
  verdict: str = "unknown"
  cases: int | None = None
  flagged: int | None = None
  flagged_from_memory: int | None = None
  flagged_context_copy_only: int | None = None
  rule: str = ""
  current: bool = False
  generated_at: str = ""
  error: str | None = None


@dataclass(frozen=True)
class Memorization:
  """Every probe log, oldest first."""

  probes: tuple[Probe, ...] = ()
  error: str | None = None


@dataclass(frozen=True)
class OpenItems:
  """Unchecked RUNLOG items: the total and the newest MAX_OPEN_ITEMS of them."""

  total: int = 0
  items: tuple[str, ...] = ()
  error: str | None = None


@dataclass(frozen=True)
class Jobs:
  """Local tmux session names (empty when no tmux server runs)."""

  sessions: tuple[str, ...] = ()
  error: str | None = None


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
  error: str | None = None


@dataclass(frozen=True)
class Box:
  """Tail of the running box's session log and its current stage line."""

  available: bool = False
  reason: str = ""
  instance: str = ""
  stage: str = ""
  lines: tuple[str, ...] = ()
  error: str | None = None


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


def _part[T](problems: list[str], load: Callable[[], T]) -> T | None:
  """Load one source file; a failure is noted and the panel continues without it."""
  try:
    return load()
  except Exception as error:  # one unreadable file must not hide the others
    problems.append(_reason(error))
    return None


def _run(
  command: list[str], *, timeout: float, cwd: Path | None = None
) -> subprocess.CompletedProcess[str]:
  """Run a fixed argument list (never a shell string) and capture its text output."""
  return subprocess.run(
    command, capture_output=True, text=True, timeout=timeout, cwd=cwd, check=False
  )


def _call(command: list[str], timeout: float, what: str) -> subprocess.CompletedProcess[str]:
  """Run an external tool; a missing binary or a timeout becomes an explainable gap."""
  try:
    return _run(command, timeout=timeout)
  except FileNotFoundError as error:
    raise UnavailableError(f"{command[0]} not found") from error
  except subprocess.TimeoutExpired as error:
    raise UnavailableError(f"{what} timed out") from error


def _load(path: Path) -> object:
  data: object = json.loads(path.read_text(encoding="utf-8"))
  return data


def _mapping(value: object) -> dict[str, object]:
  if not isinstance(value, dict):
    raise ValueError("expected a JSON object")
  return {str(key): item for key, item in value.items()}


def _records(value: object) -> list[dict[str, object]]:
  if not isinstance(value, list):
    raise ValueError("expected a JSON list")
  return [_mapping(item) for item in value if isinstance(item, dict)]


def _text(value: object) -> str:
  return "" if value is None else str(value)


def _number(value: object) -> float | None:
  """A float from a JSON number or numeric string, else None."""
  if isinstance(value, bool) or not isinstance(value, int | float | str):
    return None
  with suppress(ValueError):
    return float(value)
  return None


def _int(value: object) -> int | None:
  """An integer from JSON (int, integral float or digit string), else None."""
  if isinstance(value, bool):
    return None
  if isinstance(value, int):
    return value
  if isinstance(value, float) and value.is_integer():
    return int(value)
  if isinstance(value, str) and value.strip().isdigit():
    return int(value)
  return None


def _git(root: Path, *arguments: str) -> str:
  done = _run(["git", *arguments], timeout=10, cwd=root)
  if done.returncode != 0:
    raise RuntimeError(done.stderr.strip() or f"git exited {done.returncode}")
  return done.stdout


def _repository(root: Path) -> Repository:
  head, *changes = _git(root, "status", "--short", "--branch").splitlines()
  spec = head.removeprefix("## ").removeprefix("No commits yet on ")
  ahead = re.search(r"ahead (\d+)", spec)
  behind = re.search(r"behind (\d+)", spec)
  log = _git(root, "log", "--oneline", "-5").splitlines()
  return Repository(
    branch=spec.split("...")[0].split(" ")[0],
    ahead=int(ahead[1]) if ahead else 0,
    behind=int(behind[1]) if behind else 0,
    dirty=sum(1 for line in changes if line.strip()),
    subjects=tuple(line.partition(" ")[2] for line in log),
  )


def repository(root: Path) -> Repository:
  """Branch, ahead/behind, dirty file count and the last five commit subjects."""
  return _guarded(lambda: _repository(root), lambda reason: Repository(error=reason))


def _scalar(conn: sqlite3.Connection, select: str, table: str, present: set[str]) -> object:
  """One value selected from `table`, or None when the table does not exist."""
  if table not in present:
    return None
  value: object = conn.execute(f"SELECT {select} FROM {table}").fetchone()[0]
  return value


def _store(data_dir: Path) -> Store:
  path = data_dir / "store" / "agathe.db"
  if not path.is_file():
    raise FileNotFoundError(f"no store at {path}")
  with closing(
    sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=0.2)
  ) as conn:
    conn.execute("BEGIN")
    tables = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    present = {str(row[0]) for row in tables}
    counts = {table: _int(_scalar(conn, "COUNT(*)", table, present)) for table in STORE_TABLES}
    decided = _text(_scalar(conn, "MAX(decided_at)", "decisions", present))
    generated = _text(_scalar(conn, "MAX(generated_at)", "transcripts", present))
  return Store(counts=counts, newest_decision=decided or None, newest_transcript=generated or None)


def store(data_dir: Path) -> Store:
  """Read-only row counts of the unified store plus its newest decision and transcript."""
  try:
    return _store(data_dir)
  except sqlite3.OperationalError as error:
    if store_busy(error):
      return Store(busy=True)
    return Store(error=_reason(error))
  except (OSError, sqlite3.DatabaseError) as error:
    return Store(error=_reason(error))


def store_busy(error: sqlite3.Error) -> bool:
  """SQLite extended result codes retain the primary code in the low byte."""
  code = getattr(error, "sqlite_errorcode", 0)
  return (code & 0xFF) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)


def _native_tally(path: Path) -> dict[str, tuple[int, int]]:
  """Per blind letter: (rows carrying an owner score, all rows)."""
  tally: dict[str, tuple[int, int]] = {}
  with path.open(newline="", encoding="utf-8") as handle:
    for row in csv.DictReader(handle):
      blind = (row.get("model_blind_id") or "").strip()
      scored, rows = tally.get(blind, (0, 0))
      has_score = bool((row.get("score_1to5") or "").strip())
      tally[blind] = (scored + int(has_score), rows + 1)
  return tally


def _candidate(
  model: dict[str, object],
  judges: dict[str, dict[str, object]],
  verdicts: list[dict[str, object]],
  tally: dict[str, tuple[int, int]],
) -> Candidate:
  """One row; the gate comes from the native verdict when one exists, else the newest one."""
  model_id = _text(model.get("id"))
  blind = _text(model.get("blind"))
  judge: dict[str, object] = judges.get(blind, {})
  own = [entry for entry in verdicts if model_id and _text(entry.get("model")) == model_id]
  own.sort(key=lambda entry: _text(entry.get("decided_at")))
  native = [
    entry for entry in own if _text(entry.get("authority")).lower().startswith(USER_AUTHORITY)
  ]
  decisive: dict[str, object] = (native or own)[-1] if own else {}
  authority = _text(decisive.get("authority")).lower()
  # Read the source from the decisive authority instead of assuming "judge": a gate is only as
  # trustworthy as whoever produced it, and a third authority must not be relabelled.
  if authority.startswith(USER_AUTHORITY):
    source = "native"
  elif JUDGE_AUTHORITY in authority:
    source = "judge"
  else:
    source = "other"
  scored, rows = tally.get(blind, (0, 0))
  return Candidate(
    blind=blind,
    model_id=model_id,
    name=_text(model.get("name")) or _text(judge.get("name")),
    judge_mean=_number(judge.get("avg_mean")),
    judge_culture=_number(judge.get("avg_culture")),
    gate=_text(decisive.get("gate")),
    native_scored=scored,
    native_rows=rows,
    native_verdict=bool(native),
    gate_source=source if own else "",
  )


def _candidates(fluency_dir: Path) -> Candidates:
  phase0 = fluency_dir / "phase0"
  problems: list[str] = []
  registry = _part(problems, lambda: _mapping(_load(phase0 / "registry.json"))) or {}
  judged = _part(problems, lambda: _records(_load(phase0 / "judge" / "judge_summary.json"))) or []
  tally = _part(problems, lambda: _native_tally(phase0 / "scores.csv")) or {}
  models = _records(registry.get("models", []))
  verdicts = _records(registry.get("round2", []))
  judges = {_text(entry.get("candidate")): entry for entry in judged}
  rows = [_candidate(model, judges, verdicts, tally) for model in models]
  known = {row.blind for row in rows}
  rows += [
    _candidate({"blind": blind, "name": entry.get("name")}, judges, verdicts, tally)
    for blind, entry in judges.items()
    if blind not in known
  ]
  ordered = tuple(sorted(rows, key=lambda row: row.blind))
  return Candidates(rows=ordered, error="; ".join(problems) or None)


def candidates(fluency_dir: Path) -> Candidates:
  """Registry, judge summary and native score coverage joined per candidate."""
  return _guarded(lambda: _candidates(fluency_dir), lambda reason: Candidates(error=reason))


def _stamp(text: str) -> float | None:
  """Seconds since the epoch for a compact (20261130T211500Z) or ISO stamp, else None."""
  with suppress(ValueError):
    return datetime.strptime(text, "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC).timestamp()
  with suppress(ValueError):
    moment = datetime.fromisoformat(text)
    return (moment if moment.tzinfo else moment.replace(tzinfo=UTC)).timestamp()
  return None


def _probe(path: Path) -> tuple[float, Probe]:
  """(sort stamp, probe): `generated_at` when present, else the file's mtime."""
  try:
    data = _mapping(_load(path))
  except (OSError, ValueError) as error:
    return path.stat().st_mtime, Probe(file=path.name, error=_reason(error))
  generated = _text(data.get("generated_at"))
  rule = _text(data.get("rule"))
  probe = Probe(
    file=path.name,
    verdict=_text(data.get("verdict")) or "unknown",
    cases=_int(data.get("cases", data.get("sampled"))),
    flagged=_int(data.get("flagged", data.get("flagged_at_0.85"))),
    flagged_from_memory=_int(data.get("flagged_from_memory")),
    flagged_context_copy_only=_int(data.get("flagged_context_copy_only")),
    rule=rule,
    current=CURRENT_METRIC in rule.lower(),
    generated_at=generated,
  )
  stamp = _stamp(generated) if generated else None
  return (path.stat().st_mtime if stamp is None else stamp), probe


def _memorization(fluency_dir: Path) -> Memorization:
  logs = fluency_dir / "phase1" / "logs"
  if not logs.is_dir():
    raise FileNotFoundError(f"no probe logs at {logs}")
  found = [_probe(path) for path in logs.glob("memorization_*.json")]
  found.sort(key=lambda pair: pair[0])
  return Memorization(probes=tuple(probe for _, probe in found))


def memorization(fluency_dir: Path) -> Memorization:
  """Every memorization probe log, oldest first, in one normalized shape."""
  return _guarded(lambda: _memorization(fluency_dir), lambda reason: Memorization(error=reason))


def _plain(text: str) -> str:
  """Markdown emphasis, code ticks and link targets removed."""
  return " ".join(EMPHASIS.sub("", LINK.sub(r"\1", text)).split())


def _open_items(fluency_dir: Path) -> OpenItems:
  lines = (fluency_dir / "phase0" / "RUNLOG.md").read_text(encoding="utf-8").splitlines()
  items = [_plain(line.removeprefix(OPEN_ITEM)) for line in lines if line.startswith(OPEN_ITEM)]
  return OpenItems(total=len(items), items=tuple(items[-MAX_OPEN_ITEMS:]))


def open_items(fluency_dir: Path) -> OpenItems:
  """Unchecked RUNLOG items in file order (the newest section is last)."""
  return _guarded(lambda: _open_items(fluency_dir), lambda reason: OpenItems(error=reason))


def _jobs() -> Jobs:
  done = _run(["tmux", "ls"], timeout=5)
  if done.returncode == 0:
    names = (line.partition(":")[0] for line in done.stdout.splitlines())
    return Jobs(sessions=tuple(name for name in names if name))
  if any(marker in done.stderr for marker in NO_TMUX_SERVER):
    return Jobs()
  raise RuntimeError(done.stderr.strip() or f"tmux exited {done.returncode}")


def jobs() -> Jobs:
  """Local tmux sessions; no running tmux server is an empty list, not an error."""
  return _guarded(_jobs, lambda reason: Jobs(error=reason))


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


def _connection(name: str) -> tuple[str, int, str]:
  """(host, port, user) of one instance, validated before they reach ssh's arguments."""
  data = _fetch(SHOW_INSTANCE, f"{GPU_INSTANCES}/name:{name}")
  link = _mapping(_mapping(data.get("data", data)).get("connection"))
  host, user, port = _text(link.get("ip")), _text(link.get("user")), _int(link.get("port"))
  valid = SAFE_HOST.fullmatch(host) and SAFE_USER.fullmatch(user)
  if not valid or port is None or not 0 < port <= MAX_PORT:
    raise UnavailableError("instance has no usable SSH connection")
  return host, port, user


def _box(listing: Gpu) -> Box:
  if not listing.available:
    raise UnavailableError(f"no instance list: {listing.reason}")
  running = [item.name for item in listing.instances if item.status == "running"]
  if len(running) != 1:
    raise UnavailableError(f"{len(running)} instances running; the log needs exactly one")
  name = running[0]
  if not SAFE_NAME.fullmatch(name):
    raise UnavailableError("unexpected instance name")
  host, port, user = _connection(name)
  key = Path.home() / ".ssh" / "gpu_macmini"
  command = ["ssh", "-i", str(key), *SSH_OPTIONS, "-p", str(port), f"{user}@{host}", BOX_REMOTE]
  done = _call(command, 40, "ssh")
  lines = done.stdout.splitlines()
  if done.returncode == SSH_FAILURE or not lines:
    raise UnavailableError(f"ssh failed (exit {done.returncode})")
  stage = next((line for line in reversed(lines) if line.startswith(STAGE_PREFIX)), "")
  return Box(available=True, instance=name, stage=stage, lines=tuple(lines))


def box(listing: Gpu) -> Box:
  """Session log tail of the single running instance, read over SSH (slow)."""
  return _guarded(lambda: _box(listing), lambda reason: Box(reason=reason))
