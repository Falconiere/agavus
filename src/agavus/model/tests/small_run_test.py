"""A partial final update must honor the exact token budget in the saved checkpoint."""

import json
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, models

from agavus.model.bundle import digest
from agavus.model.small_run import PARAMETERS, Growth, _windows, small_config, train
from agavus.model.tokenizer import END, VOCAB_SIZE, save_tokenizer


def test_exact_budget_trains_and_reloads_a_partial_final_update(tmp_path: Path) -> None:
  config = small_config("cpu")
  tokens = tmp_path / "tokenizer.json"
  vocab = {str(i): i for i in range(1, VOCAB_SIZE)} | {END: 0}
  save_tokenizer(Tokenizer(models.WordLevel(vocab)), tokens)
  budget = config.context + 1
  inputs = tmp_path / "inputs.pt"
  ids = torch.arange(budget + 1) % 31
  torch.save(
    {"train": ids, "validation": ids[1:].unsqueeze(0), "tokenizer_sha256": digest(tokens)}, inputs
  )
  folder = tmp_path / "run"
  train(tokens, inputs, folder, "cpu", budget)
  record = json.loads((folder / "profile.json").read_bytes())
  assert record["processed_tokens"] == record["target_tokens"] == budget
  assert record["optimizer_steps"] == (budget + config.context - 1) // config.context
  assert record["parameters"] == PARAMETERS
  assert record["checkpoint"] == "verified"
  assert record["weights_sha256"] == digest(folder / "weights.pt")

  extension = tmp_path / "extended.pt"
  grown = tmp_path / "grown"
  combined = torch.cat((ids, torch.arange(7)))
  payload = torch.load(inputs, weights_only=True)
  options = Growth(folder, inputs, config.layers + 2, 4, "cpu", 72)
  torch.save(payload | {"train": combined}, extension)
  train(tokens, extension, grown, options, len(combined) - 1)
  continued = json.loads((grown / "profile.json").read_bytes())
  assert continued["previous_tokens"] == budget
  assert continued["processed_tokens"] == len(combined) - 1
  assert continued["parent_weights_sha256"] == record["weights_sha256"]
  assert continued["parameters"] > PARAMETERS
  assert continued["resume_verified"]
  assert digest(folder / "weights.pt") == record["weights_sha256"]
  combined[0] += 1
  torch.save(payload | {"train": combined}, extension)
  with pytest.raises(ValueError, match="prefix"):
    train(tokens, extension, grown, options, len(combined) - 1)


def test_batched_windows_score_each_target_once() -> None:
  ids = torch.arange(24)
  rows = list(_windows(ids, 4, 3))
  assert [tuple(row.shape) for row in rows] == [(3, 5), (2, 5), (1, 4)]
  assert torch.equal(torch.cat([row[:, 1:].reshape(-1) for row in rows]), ids[1:])
