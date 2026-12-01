"""Reviewed text bytes and duplicate accounting survive retries and simultaneous writers."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from agavus.corpus.statutes import STATUTES
from agavus.store.dialogue_pool import Dialogue, Review, admit, snapshot

GOOD = Review("claude-opus-5-5", "high", 5, 4, True, "Coerente.")


def _example(text: str, ref: str) -> Dialogue:
  return Dialogue(
    (("user", text), ("assistant", "Sim.")), "fixture", ref, "synthetic", {"Claude": GOOD}
  )


def test_one_reviewed_copy_counts_only_turn_bytes_across_retries(tmp_path: Path) -> None:
  row = _example("Maçã?", "one")
  assert admit(tmp_path, row) == admit(tmp_path, row) == "accepted"
  assert admit(tmp_path, _example("MAÇÃ!", "two")) == "duplicate"
  assert admit(tmp_path, _example("MAÇÃ!", "two")) == "duplicate"
  rejected = replace(_example("Pera?", "three"), reviews={"Claude": replace(GOOD, supported=False)})
  assert admit(tmp_path, rejected) == "rejected"
  assert admit(tmp_path, _example("a@exemplo.org", "four")) == "filtered"
  state = snapshot(tmp_path)
  assert [state[k] for k in ("accepted", "reviewed", "duplicates", "bytes")] == [
    1,
    2,
    1,
    len("Maçã?Sim.".encode()),
  ]


def test_target_is_checked_in_the_same_transaction_as_admission(tmp_path: Path) -> None:
  snapshot(tmp_path)

  def submit(word: str) -> str:
    return admit(tmp_path, _example(word, word), target_bytes=1)

  with ThreadPoolExecutor(2) as workers:
    assert sorted(workers.map(submit, ("Um", "Dois"))) == ["accepted", "full"]
  assert snapshot(tmp_path)["accepted"] == 1


def test_official_statute_url_allows_year_digits_but_not_phone_suffix_or_unrelated_url(
  tmp_path: Path,
) -> None:
  official = STATUTES[0].url + ", art. 28"
  assert admit(tmp_path, _example("Texto oficial limpo.", official)) == "accepted"
  assert admit(tmp_path, _example("Sufixo telefônico.", official + " 61999998888")) == "filtered"
  assert admit(tmp_path, _example("Telefone no turno 61999998888.", official)) == "filtered"
  assert admit(tmp_path, _example("URL alheia.", "https://example.test/2004-2006")) == "filtered"
