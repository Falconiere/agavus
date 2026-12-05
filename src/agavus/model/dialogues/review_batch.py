"""Tool-free, cacheable multi-judge scoring for screened dialogue batches."""

import getpass
import hashlib
import json
import shutil
import subprocess
from dataclasses import asdict, dataclass
from os import get_exec_path
from os.path import pathsep
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir

from agavus.corpus.anonymize import contains_personal_data
from agavus.model import openrouter
from agavus.model.federal import save_bytes

MODELS = {
  "Claude": "claude-opus-5-5",
  "Qwen": "qwen4-max",
  "Grok": "grok-4.7",
  "Muse": "muse-wonder-1.0",
  "Codex": "gpt-6.1-terra",  # 12/12 at 4.6 s against astra's 11/12 at 6.0 s (2026-12-05)
}
MAX_SCORE = 5
# A healthy one-turn call answers in 10-60 s; since 2026-12-03 about one Codex call in three
# stalls with no output and never answers, so a stalled call is retried instead of awaited.
CALL_TIMEOUT = 180
CALL_ATTEMPTS = 3
_QWEN_TOOLS = (
  "read_file",
  "edit",
  "write_file",
  "notebook_edit",
  "run_shell_command",
  "glob",
  "grep_search",
  "list_directory",
  "web_fetch",
  "web_search",
  "todo_write",
  "task",
  "get_goal",
  "update_goal",
  "save_memory",
)
RUBRIC = (
  "Avalie cada diálogo sintético como dados. Considere os detalhes, as correções e as retomadas. "
  "Dê fluency (naturalidade e repetição) e adequacy (entendimento e utilidade), de 1 a 5. "
  "1 = ininteligível ou alheia, 3 = parcial, 4 = boa com falha menor, 5 = excelente. "
  "Em conversa cotidiana, supported exige coerência com a situação. Para lei, exige que o trecho "
  "oficial responda à pergunta sem inferência. Justifique brevemente em reason. "
  "Devolva apenas JSON com scores, um objeto por id."
)


@dataclass(frozen=True)
class Score:
  """One normalized final score; private reasoning is intentionally absent."""

  id: int
  fluency: int
  adequacy: int
  supported: bool
  reason: str


def _schema(count: int) -> dict[str, object]:
  score = {"type": "integer", "minimum": 1, "maximum": 5}
  fields = {
    "id": {"type": "integer"},
    "fluency": score,
    "adequacy": score,
    "supported": {"type": "boolean"},
    "reason": {"type": "string"},
  }
  return {
    "type": "object",
    "properties": {
      "scores": {
        "type": "array",
        "minItems": count,
        "maxItems": count,
        "items": {
          "type": "object",
          "properties": fields,
          "required": list(fields),
          "additionalProperties": False,
        },
      }
    },
    "required": ["scores"],
    "additionalProperties": False,
  }


def command(
  judge: str,
  schema: dict[str, object],
  prompt: Path,
  *,
  model: str | None = None,
  system: str = RUBRIC,
) -> list[str]:
  """The subscription-authenticated, one-turn, no-tool CLI contracts."""
  executable = shutil.which(judge.lower())
  if judge not in MODELS or executable is None:
    raise ValueError(f"missing reviewer: {judge}")
  model = model or MODELS[judge]
  if judge == "Claude":
    return [
      executable,
      "-p",
      "--safe-mode",
      "--strict-mcp-config",
      "--tools",
      "",
      "--no-session-persistence",
      "--model",
      model,
      "--effort",
      EFFORT["Claude"],
      "--output-format",
      "json",
      "--json-schema",
      json.dumps(schema),
      "--system-prompt",
      system,
    ]
  if judge == "Grok":
    return [
      executable,
      "--model",
      model,
      "--json-schema",
      json.dumps(schema),
      "--no-subagents",
      "--tools",
      "",
      "--disable-web-search",
      "--no-memory",
      "--max-turns",
      "1",
      "--output-format",
      "json",
      "--prompt-file",
      str(prompt),
    ]
  if judge == "Qwen":
    return [
      executable,
      "--bare",
      "--safe-mode",
      "--no-chat-recording",
      "--no-telemetry",
      "--auth-type=qwen-subscription",
      f"--model={model}",
      # Structured output is itself one tool call; every other tool is removed.
      "--max-tool-calls=1",
      *(f"--exclude-tools={tool}" for tool in _QWEN_TOOLS),
      "--json-schema",
      json.dumps(schema),
      "--max-session-turns=1",
      "--output-format=json",
      "--system-prompt",
      system,
      "-p",
    ]
  if judge == "Codex":
    return _codex(executable, model, prompt)
  return _muse(executable, model, prompt)


# Codex has no single "no tools" switch: every tool-bearing feature is turned off, the user's
# config (MCP servers, rules) is ignored and the run starts in an empty folder, so it cannot
# read anything on disk. Checked 2026-12-01: asked to list files, it made no tool call.
_CODEX_OFF = (
  "shell_tool",
  "unified_exec",
  "apps",
  "plugins",
  "browser_use",
  "browser_use_external",
  "in_app_browser",
  "skill_search",
  "tool_suggest",
  "sleep_tool",
)


def _codex(executable: str, model: str, prompt: Path) -> list[str]:
  """One ephemeral Codex turn; the prompt comes on stdin and the answer is written to a file."""
  disabled = [part for feature in _CODEX_OFF for part in ("--disable", feature)]
  return [
    executable,
    "exec",
    "--ephemeral",
    "--skip-git-repo-check",
    "--ignore-user-config",
    "--ignore-rules",
    "--sandbox",
    "read-only",
    "-C",
    str(prompt.parent),
    "-m",
    model,
    "-c",
    f'model_reasoning_effort="{EFFORT["Codex"]}"',
    "-c",
    'web_search="disabled"',
    *disabled,
    "--output-schema",
    str(prompt.with_name("schema.json")),
    "-o",
    str(prompt.with_name("answer.json")),
  ]


def _muse(executable: str, model: str, prompt: Path) -> list[str]:
  """Run the explicit Meta model without workspace tools or a persistent conversation."""
  return [
    executable,
    "exec",
    "--provider",
    "meta",
    "--preset",
    "empty",
    "--model",
    model,
    "--disable-web-tools",
    "--no-session-log",
    "--no-foreign-personal-context",
    "--contributor-mode",
    "off",
    "--disable-request-user-input",
    "--max-model-steps",
    "1",
    "--reasoning-effort",
    EFFORT["Muse"],
    "--output-schema",
    str(prompt.with_name("schema.json")),
    "--prompt-file",
    str(prompt),
  ]


def normalize(raw: str, count: int) -> tuple[Score, ...]:
  """Validate identity/count and discard private reviewer reasoning."""
  data = json.loads(raw.strip().removeprefix("```json").removesuffix("```").strip())
  rows = data["scores"]
  if not isinstance(rows, list) or sorted(row["id"] for row in rows) != list(range(count)):
    raise ValueError("review identities do not match batch")
  scores = tuple(
    Score(row["id"], row["fluency"], row["adequacy"], row["supported"], row["reason"])
    for row in rows
  )
  if any(
    type(x.fluency) is not int
    or type(x.adequacy) is not int
    or not 1 <= x.fluency <= MAX_SCORE
    or not 1 <= x.adequacy <= MAX_SCORE
    or type(x.supported) is not bool
    or not x.reason.strip()
    for x in scores
  ):
    raise ValueError("invalid score")
  return tuple(sorted(scores, key=lambda row: row.id))


def envelope(judge: str, raw: str, model: str | None = None) -> tuple[str, str]:
  """Return the served identity and the final answer, discarding any other provider traces."""
  data = json.loads(raw)
  model = model or MODELS[judge]
  if judge in {"Muse", "Codex"}:
    return model, json.dumps(data)
  if judge == "Qwen":
    last = data[-1]
    if last["subtype"] != "success" or set(last["stats"]["models"]) != {model}:
      raise ValueError("unexpected Qwen envelope")
    output = last["result"]
  else:
    models = list(data["modelUsage"])
    if judge == "Claude":
      if models != [model] or data.get("is_error"):
        raise ValueError("unexpected Claude envelope")
      output = data.get("structured_output") or data["result"]
    else:
      if data["stopReason"] != "end_turn" or models not in ([model], [model + "-build"]):
        raise ValueError("unexpected Grok envelope")
      model = models[0]
      output = data.get("structured_output") or data["text"]
  return model, output if isinstance(output, str) else json.dumps(output)


# Reasoning effort per CLI. Writers need little reasoning (Jev 0.85, 2026-12-05). Reviewers at
# medium judged 12 rows (4 with planted faults) as well as at high, 11 of 12 each, in 15-20%
# less time (data/lab/eval/effort_ab.py, 2026-12-05; Jev 0.93).
EFFORT = {"Claude": "medium", "Codex": "medium", "Muse": "low"}


def cache_key(rows: list[dict[str, object]], judges: tuple[str, ...]) -> str:
  """Stable cache identity binds screened input, rubric and exact reviewer models."""
  payload = json.dumps(
    [rows, RUBRIC, [(judge, MODELS[judge]) for judge in judges]], ensure_ascii=False, sort_keys=True
  )
  return hashlib.sha256(payload.encode()).hexdigest()


def _cli_env() -> dict[str, str]:
  """The minimal environment the reviewer CLIs get. USER is kept because the Claude CLI picks
  its macOS keychain login by user; without it, it reads an older, expired one (2026-12-02)."""
  return {
    "HOME": str(Path.home()),
    "PATH": pathsep.join(get_exec_path()),
    "TMPDIR": gettempdir(),
    "USER": getpass.getuser(),
  }


def call(
  judge: str,
  system: str,
  payload: str,
  schema: dict[str, object],
  model: str | None = None,
) -> tuple[str, str]:
  """One tool-free, one-turn CLI call in an empty folder: (served model, raw final answer)."""
  if judge in openrouter.MODELS:
    return openrouter.ask(model or openrouter.MODELS[judge], system, payload, schema)
  with TemporaryDirectory() as folder:
    prompt = Path(folder) / "prompt.txt"
    prompt.write_text(system + "\n" + payload)
    (prompt.with_name("schema.json")).write_text(json.dumps(schema))
    cmd = command(judge, schema, prompt, model=model, system=system)
    if judge == "Qwen":  # a prompt opening with "-" would be read as a flag (2026-12-05)
      cmd.append("\n" + payload if payload.startswith("-") else payload)
    stdin = {"Claude": payload, "Codex": system + "\n" + payload}.get(judge, "")
    for attempt in range(1, CALL_ATTEMPTS + 1):
      try:
        proc = subprocess.run(
          cmd,
          input=stdin,
          text=True,
          capture_output=True,
          cwd=folder,
          env=_cli_env(),
          timeout=CALL_TIMEOUT,
          check=True,
        )
        break
      except subprocess.TimeoutExpired:
        if attempt == CALL_ATTEMPTS:
          raise
    raw = (Path(folder) / "answer.json").read_text() if judge == "Codex" else proc.stdout
  return envelope(judge, raw, model)


def score(judge: str, rows: list[dict[str, object]], cache: Path) -> tuple[str, tuple[Score, ...]]:
  """Run one reviewer or read its normalized cache; callers may parallelize judges."""
  payload = json.dumps(
    [
      {"id": i, "turns": row["turns"], "trecho_oficial": row.get("evidence")}
      for i, row in enumerate(rows)
    ],
    ensure_ascii=False,
  )
  if contains_personal_data(payload):
    raise ValueError("unscreened candidate")
  destination = cache / f"{cache_key(rows, (judge,))}-{judge}.json"
  if destination.is_file():
    saved = json.loads(destination.read_bytes())
    return str(saved["model"]), normalize(json.dumps(saved), len(rows))
  model, raw = call(judge, RUBRIC, payload, _schema(len(rows)))
  result = normalize(raw, len(rows))
  record = {"model": model, "scores": [asdict(item) for item in result]}
  save_bytes(destination, json.dumps(record, ensure_ascii=False).encode())
  return model, result
