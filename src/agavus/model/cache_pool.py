"""Run slow external calls a few at a time and cache each result as one JSON file.

A job whose file already exists is skipped; a failed job writes nothing, so the next run retries
it. Files are written beside their target and renamed, so a crash never leaves half a record.
A pool's `salt` (a fingerprint of the prompts and models) goes into every file name, so changing
a prompt or a model redoes only the work it changes and never reuses stale output.
"""

import hashlib
import json
import subprocess
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import httpx
import openai

type Record = dict[str, object]
SALT = 10  # hex characters of the salt kept in file names
FAILURES = (
  subprocess.SubprocessError,
  httpx.HTTPError,
  openai.APIError,
  ValueError,
  KeyError,
  TypeError,
)


@dataclass(frozen=True)
class Pool:
  """Where results are cached, how progress is shown and how many calls run at once."""

  folder: Path
  report: Callable[[str], None]
  workers: int
  salt: str = ""  # empty keeps the plain `<id>.json` names of caches written before salts


def run_cached[T](
  items: Sequence[T], key: Callable[[T], str], work: Callable[[int, T], Record], pool: Pool
) -> list[Record]:
  """Process every uncached item (its index lets callers rotate models); return all records."""
  folder, report = pool.folder, pool.report
  folder.mkdir(parents=True, exist_ok=True)

  def name(item: T) -> str:
    return f"{key(item)}-{pool.salt[:SALT]}" if pool.salt else key(item)

  todo = [
    (i, item) for i, item in enumerate(items) if not (folder / f"{name(item)}.json").is_file()
  ]
  failed: list[str] = []

  def one(job: tuple[int, T]) -> None:
    index, item = job
    try:
      record = work(index, item)
    except FAILURES as error:
      failed.append(type(error).__name__)
      return
    part = folder / f"{name(item)}.part"
    part.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    part.replace(folder / f"{name(item)}.json")

  done = len(items) - len(todo)
  with ThreadPoolExecutor(max_workers=pool.workers) as threads:
    for _ in threads.map(one, todo):
      done += 1
      report(f"{done}/{len(items)} done, {len(failed)} failed (retried next run)")
  paths = sorted({folder / f"{name(item)}.json" for item in items})
  return [json.loads(path.read_text()) for path in paths if path.is_file()]


def salt(*parts: object) -> str:
  """A stable fingerprint of what produces a result: prompts, schemas and model names."""
  text = json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str)
  return hashlib.sha256(text.encode()).hexdigest()
