"""Restore or reject real checkpoint files generated with a synthetic text bundle."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from agavus.model.agathe import AgatheConfig, AgatheModel, start
from agavus.model.agathe_run import save_run
from agavus.model.bundle import (
  Texts,
  bundle_bytes,
  digest,
  read_bundle,
  with_local,
  write_bundle,
)
from agavus.model.checkpoint import load_checkpoint
from agavus.model.federal import LAWS
from agavus.model.report import SAMPLE_CHARS, SAMPLE_SEED
from agavus.model.tests.federal_test import write_federal_inputs
from agavus.model.tokenizer import save_tokenizer, train_tokenizer

TOKENIZER = train_tokenizer(["abc bca", "abc cab"] * 5, 300)


@pytest.fixture
def checkpoint(tmp_path: Path) -> tuple[Path, Path]:
  run, bundle = tmp_path / "run", tmp_path / "texts.json"
  sha = write_bundle(bundle, Texts(("only held out", "abc", "bca")))
  save_tokenizer(TOKENIZER, tmp_path / "tokenizer.json")
  config = AgatheConfig(context=4, width=8, heads=2, kv_heads=1, layers=1, rope_base=500.0)
  model = start(TOKENIZER, config)
  sample = model.sample(seed=SAMPLE_SEED, max_chars=SAMPLE_CHARS)
  record: dict[str, object] = {
    "config": {**asdict(model.config), "device": "cuda"},
    "data_sha256": sha,
    "tokenizer_sha256": digest(tmp_path / "tokenizer.json"),
    "sample": sample,
  }
  save_run(run, model, record)
  return run, bundle


def _load(run: Path, bundle: Path, data_dir: Path | None = None) -> AgatheModel:
  return load_checkpoint(run, bundle, bundle.with_name("tokenizer.json"), data_dir)


def test_load_rebuilds_the_recorded_shape_and_replays_saved_sample(
  checkpoint: tuple[Path, Path],
) -> None:
  run, bundle = checkpoint
  loaded = _load(run, bundle)
  assert all(p.device.type == "cpu" for p in loaded.parameters())
  assert (loaded.config.kv_heads, loaded.config.rope_base) == (1, 500.0)
  sample = json.loads((run / "run.json").read_bytes())["sample"]
  assert loaded.sample(seed=SAMPLE_SEED, max_chars=SAMPLE_CHARS) == sample


@pytest.mark.parametrize("artifact", ["texts.json", "model.pt", "run.json", "tokenizer.json"])
def test_reports_the_incompatible_artifact(checkpoint: tuple[Path, Path], artifact: str) -> None:
  run, bundle = checkpoint
  if artifact == "model.pt":
    weights = torch.load(run / artifact, weights_only=True)
    weights[0] = weights[0][0]
    torch.save(weights, run / artifact)
  elif artifact == "texts.json":
    write_bundle(bundle, Texts(("changed",)))
  elif artifact == "tokenizer.json":
    save_tokenizer(train_tokenizer(["outro texto"] * 3, 280), bundle.with_name(artifact))
  else:
    (run / artifact).write_text("{}")
  with pytest.raises(ValueError, match=artifact):
    _load(run, bundle)


def test_heads_rope_cannot_split_are_refused(checkpoint: tuple[Path, Path]) -> None:
  run, bundle = checkpoint
  record = json.loads((run / "run.json").read_bytes())
  record["config"]["kv_heads"] = 3
  (run / "run.json").write_text(json.dumps(record))
  with pytest.raises(ValueError, match="key/value"):
    _load(run, bundle)


def test_corrupt_weight_file_names_the_checkpoint(checkpoint: tuple[Path, Path]) -> None:
  run, bundle = checkpoint
  (run / "model.pt").write_bytes(b"bad")
  with pytest.raises(ValueError, match=r"model\.pt"):
    _load(run, bundle)


def test_federal_run_checks_the_bundle_plus_local_federal_text(
  checkpoint: tuple[Path, Path], tmp_path: Path
) -> None:
  run, bundle = checkpoint
  folder = write_federal_inputs(tmp_path, read_bundle(bundle), "Art. 1º Lei.")
  record = json.loads((run / "run.json").read_bytes())
  record["extras"] = ["civil", "federal"]
  texts = with_local(tmp_path, ["federal"])
  record["data_sha256"] = hashlib.sha256(bundle_bytes(texts)).hexdigest()
  (run / "run.json").write_text(json.dumps(record))
  assert _load(run, bundle, tmp_path).size() > 0
  with pytest.raises(ValueError, match="SHA-256"):
    _load(run, bundle)
  (folder / f"{LAWS[0].stem}.jsonl").write_text('{"text":"Art. 2º Outra."}\n', encoding="utf-8")
  with pytest.raises(ValueError, match="SHA-256"):
    _load(run, bundle, tmp_path)


def test_self_contained_bundle_needs_no_local_texts(
  checkpoint: tuple[Path, Path], tmp_path: Path
) -> None:
  run, _ = checkpoint
  bundle = tmp_path / "with-djen.json"
  sha = write_bundle(bundle, Texts(("only held out", "abc", "bca"), {"djen": ("decisão",)}))
  record = json.loads((run / "run.json").read_bytes())
  (run / "run.json").write_text(json.dumps({**record, "extras": ["djen"], "data_sha256": sha}))
  empty = tmp_path / "no-corpus-here"
  empty.mkdir()
  assert _load(run, bundle, empty).size() > 0
