"""The depth comparison uses the specified shapes and rejects unstable candidates."""

import json
from pathlib import Path

import pytest
import torch

from agavus.model.agathe import AgatheConfig, start
from agavus.model.depth_pilot import Shape, candidates, run_candidate, summarize, winner
from agavus.model.tokenizer import save_tokenizer, train_tokenizer


def test_parameters_and_selection_boundaries() -> None:
  assert [(p.config.layers, p.parameters) for p in candidates("cpu")] == [
    (22, 1033201664),
    (40, 1041360384),
  ]
  wide = {
    "candidate": "wide",
    "stable": True,
    "tokens_per_second": 100,
    "peak_memory_bytes": 12,
    "cached_tokens_per_second": 7,
  }
  deep = dict(wide, candidate="deep", tokens_per_second=104, peak_memory_bytes=11)
  assert winner([wide, deep]) == "deep"
  assert winner([wide, dict(deep, peak_memory_bytes=13)]) == "wide"
  assert winner([wide, dict(deep, tokens_per_second=106, peak_memory_bytes=13)]) == "deep"
  assert winner([wide, dict(deep, stable=False)]) == "wide"
  with pytest.raises(ValueError):
    winner([dict(wide, stable=False), dict(deep, stable=False)])


def test_complete_profile_reloads_and_resumes(tmp_path: Path) -> None:
  tokenizer = train_tokenizer(["Texto sintético para o piloto."], 270)
  path = tmp_path / "tokens.json"
  save_tokenizer(tokenizer, path)
  config = AgatheConfig(context=12, width=16, heads=2, kv_heads=1, layers=3, batch=1)
  shape = Shape("small", config, start(tokenizer, config).size())
  rows = torch.arange(25 * (config.context + 1)).view(25, -1) % tokenizer.get_vocab_size()
  inputs = tmp_path / "batches.pt"
  torch.save({"train": rows, "validation": rows[:1]}, inputs)
  out = tmp_path / "out"
  run_candidate(shape, path, inputs, out)
  report = json.loads((out / "profile.json").read_text())
  assert report["timed_tokens"] == 20 * config.context
  assert report["processed_tokens"] == 25 * config.context
  assert report["stable"] and report["resume_verified"]
  assert len(report["blocks"]) == config.layers
  assert all(b["finite_nonzero_gradient"] for b in report["blocks"])
  assert (out / "weights.pt").is_file()


def test_summary_refuses_different_batches(tmp_path: Path) -> None:
  for shape in candidates("mps"):
    folder = tmp_path / shape.name
    folder.mkdir()
    (folder / "profile.json").write_text(
      json.dumps(
        {
          "candidate": shape.name,
          "batches_sha256": shape.name,
          "parameters": shape.parameters,
        }
      )
    )
  with pytest.raises(ValueError, match="batches_sha256"):
    summarize(tmp_path, 1000)
