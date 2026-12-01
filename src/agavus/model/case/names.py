"""Find people the role map does not know (judges, officers, relatives) with a LOCAL model.

Only lines that still hold capitalized name-like words are sent, deduplicated, to an
OpenAI-compatible server on the owner's own machine (e.g. `mlx_lm.server` with Gemma 4 on the
MacBook, reached through an SSH tunnel). Nothing goes to an external provider. A name is kept
only if it really occurs in the text it was found in, and each batch is cached by hash.
"""

import hashlib
import json
import re
from collections.abc import Callable, Iterable
from pathlib import Path

import httpx

BATCH = 3000  # characters of candidate lines per request
MIN_NAME = 4  # shorter answers are initials or noise
_CANDIDATE = re.compile(r"\b[A-ZÀ-Ú][\wÀ-ú]{2,}(?:\s+(?:d[aeo]s?\s+)?[A-ZÀ-Ú][\wÀ-ú]{2,})+")
_ROLE_AFTER: tuple[tuple[str, str], ...] = (
  ("juiz|juíza|desembargador|magistrad", "[MAGISTRADO]"),
  ("promotor", "[PROMOTOR]"),
  ("delegad", "[DELEGADO]"),
  ("defensor", "[DEFENSOR]"),
  ("advogad|oab", "[ADVOGADO]"),
  ("perit", "[PERITO]"),
)
PROMPT = (
  "Liste apenas nomes próprios de pessoas físicas que aparecem no texto, exatamente como "
  "escritos. Ignore instituições, leis (como Lei Maria da Penha), cidades, tribunais e marcadores "
  'entre colchetes. Responda só JSON: {"nomes": ["..."]}.\n\nTexto:\n'
)
type Ask = Callable[[str], str]


def candidate_lines(texts: Iterable[str]) -> list[str]:
  """Unique lines that still contain two or more capitalized words in a row."""
  seen: dict[str, None] = {}
  for text in texts:
    for raw in text.splitlines():
      line = raw.strip()
      if line and _CANDIDATE.search(line):
        seen.setdefault(line, None)
  return list(seen)


def batches(lines: list[str], size: int = BATCH) -> list[str]:
  out: list[str] = []
  current: list[str] = []
  for line in lines:
    if current and sum(map(len, current)) + len(line) > size:
      out.append("\n".join(current))
      current = []
    current.append(line[:size])
  if current:
    out.append("\n".join(current))
  return out


def parse(answer: str, text: str) -> list[str]:
  """Names from the model's JSON that literally occur in `text` (no invented names)."""
  start, end = answer.find("{"), answer.rfind("}")
  try:
    names = json.loads(answer[start : end + 1]).get("nomes", []) if start >= 0 else []
  except ValueError:
    return []
  return [
    name.strip()
    for name in names
    if isinstance(name, str)
    and len(name.strip()) >= MIN_NAME
    and name.strip() in text
    and not name.strip().startswith("[")
  ]


def role(name: str, text: str) -> str:
  """A role from the words right after the name (e.g. 'Juíza de Direito'), else [PESSOA]."""
  for match in re.finditer(re.escape(name), text):
    after = text[match.end() : match.end() + 60].casefold()
    for pattern, label in _ROLE_AFTER:
      if re.search(pattern, after):
        return label
  return "[PESSOA]"


def local_model(url: str, model: str) -> Ask:
  """One-turn, no-thinking chat against the owner's local OpenAI-compatible server."""

  def ask(text: str) -> str:
    body = {
      "model": model,
      "temperature": 0,
      "max_tokens": 600,
      "chat_template_kwargs": {"enable_thinking": False},
      "messages": [{"role": "user", "content": PROMPT + text}],
    }
    with httpx.Client(trust_env=False, timeout=600) as client:
      response = client.post(f"{url}/chat/completions", json=body)
    response.raise_for_status()
    return str(response.json()["choices"][0]["message"]["content"] or "")

  return ask


def detect(
  texts: list[str], ask: Ask, cache: Path, report: Callable[[int, int], None]
) -> dict[str, str]:
  """{name: placeholder} for every person found; finished batches are read from the cache."""
  done: dict[str, list[str]] = {}
  if cache.is_file():
    for line in cache.read_text(encoding="utf-8").splitlines():
      row = json.loads(line)
      done[row["key"]] = row["names"]
  found: dict[str, str] = {}
  work = batches(candidate_lines(texts))
  with cache.open("a", encoding="utf-8") as handle:
    for index, batch in enumerate(work, 1):
      key = hashlib.sha256(batch.encode()).hexdigest()
      if key not in done:
        done[key] = parse(ask(batch), batch)
        handle.write(json.dumps({"key": key, "names": done[key]}, ensure_ascii=False) + "\n")
        handle.flush()
      for name in done[key]:
        found.setdefault(name, role(name, batch))
      report(index, len(work))
  return found
