"""Cached slow calls: finished work is never redone, changed prompts redo only their own work."""

from pathlib import Path

from agavus.model.cache_pool import Pool, Record, run_cached, salt


def _run(folder: Path, ids: list[str], prompt: str, calls: list[str]) -> list[Record]:
  def work(_: int, item: str) -> Record:
    calls.append(item)
    if item == "bad":
      raise ValueError("the teacher returned no JSON")
    return {"id": item, "prompt": prompt}

  return run_cached(ids, str, work, Pool(folder, lambda _: None, 2, salt("teacher", prompt)))


def test_unchanged_work_is_reused_and_a_new_prompt_redoes_it(tmp_path: Path) -> None:
  calls: list[str] = []
  first = _run(tmp_path, ["a", "b", "bad"], "v1", calls)
  assert [r["id"] for r in first] == ["a", "b"] and sorted(calls) == ["a", "b", "bad"]
  calls.clear()
  again = _run(tmp_path, ["a", "b", "bad"], "v1", calls)
  assert calls == ["bad"] and again == first  # only the failed job is retried
  calls.clear()
  changed = _run(tmp_path, ["a"], "v2", calls)
  assert calls == ["a"] and changed == [{"id": "a", "prompt": "v2"}]  # no stale v1 record


def test_an_empty_salt_keeps_the_old_file_names(tmp_path: Path) -> None:
  (tmp_path / "a.json").write_text('{"id": "a", "old": true}')
  pool = Pool(tmp_path, lambda _: None, 1)
  records = run_cached(["a"], str, lambda _i, item: {"id": item}, pool)
  assert records == [{"id": "a", "old": True}]
