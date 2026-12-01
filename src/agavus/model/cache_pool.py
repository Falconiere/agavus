"""Run slow external calls a few at a time and cache each result as one JSON file.

A job whose file already exists is skipped; a failed job writes nothing, so the next run retries
it. Files are written beside their target and renamed, so a crash never leaves half a record.
"""

import json
import subprocess
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

type Record = dict[str, object]
FAILURES = (subprocess.SubprocessError, ValueError, KeyError, TypeError)


@dataclass(frozen=True)
class Pool:
  """Where results are cached, how progress is shown and how many calls run at once."""

  folder: Path
  report: Callable[[str], None]
  workers: int


def run_cached[T](
  items: Sequence[T], key: Callable[[T], str], work: Callable[[int, T], Record], pool: Pool
) -> list[Record]:
  """Process every uncached item (its index lets callers rotate models); return all records."""
  folder, report = pool.folder, pool.report
  folder.mkdir(parents=True, exist_ok=True)
  todo = [(i, item) for i, item in enumerate(items) if not (folder / f"{key(item)}.json").is_file()]
  failed: list[str] = []

  def one(job: tuple[int, T]) -> None:
    index, item = job
    try:
      record = work(index, item)
    except FAILURES as error:
      failed.append(type(error).__name__)
      return
    part = folder / f"{key(item)}.part"
    part.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    part.replace(folder / f"{key(item)}.json")

  done = len(items) - len(todo)
  with ThreadPoolExecutor(max_workers=pool.workers) as threads:
    for _ in threads.map(one, todo):
      done += 1
      report(f"{done}/{len(items)} done, {len(failed)} failed (retried next run)")
  return [json.loads(path.read_text()) for path in sorted(folder.glob("*.json"))]
