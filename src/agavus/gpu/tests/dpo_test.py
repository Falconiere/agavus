"""DPO's validation pairs are a fixed seeded share, and the trainer is told to keep it."""

import json

from agavus.gpu.dpo import KEYS, VALID_ROWS
from agavus.gpu.sft import split


def test_split_is_seeded_and_keeps_the_pairs_whole() -> None:
  rows = [
    {"prompt": [{"role": "user", "content": f"q{i}"}], "chosen": [], "rejected": [], "n": i}
    for i in range(100)
  ]
  lines = [json.dumps(row) for row in rows]
  train, valid = split(lines, (*KEYS, "n"), VALID_ROWS)
  assert len(valid) == VALID_ROWS and len(train) == 100 - VALID_ROWS
  assert split(lines, (*KEYS, "n"), VALID_ROWS) == (train, valid)
  assert sorted(int(str(row["n"])) for row in train + valid) == list(range(100))
