"""A pilot import can be retried without duplicating runs or accepting modified weights."""

import hashlib
import json
from contextlib import closing
from pathlib import Path

import pytest

from agavus.store.pilots import register
from agavus.store.registry import connect


def test_repeated_pilot_import_and_content_check(tmp_path: Path) -> None:
  weight = tmp_path / "weights.pt"
  weight.write_bytes(b"synthetic")
  profile = {
    "candidate": "fixture",
    "stage": "complete",
    "resume_verified": True,
    "updated_at": "today",
    "parameters": 10,
    "weights_sha256": hashlib.sha256(b"synthetic").hexdigest(),
  }
  (tmp_path / "profile.json").write_text(json.dumps(profile))
  assert register(tmp_path, tmp_path) == register(tmp_path, tmp_path)
  with closing(connect(tmp_path)) as db:
    assert db.execute("SELECT count(*) FROM run_models").fetchone() == (1,)
  weight.write_bytes(b"changed")
  with pytest.raises(ValueError, match="digest"):
    register(tmp_path, tmp_path)
