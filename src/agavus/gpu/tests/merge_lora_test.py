"""Blending adapters: the blend's weight update equals the weighted sum of theirs."""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from agavus.gpu.merge_lora import CONFIG, WEIGHTS, blend

RANK = 4
KEY = "base_model.model.layers.0.q_proj.lora_{}.weight"


def _adapter(folder: Path, rank: int, alpha: int, seed: int) -> tuple[torch.Tensor, float]:
  generator = torch.Generator().manual_seed(seed)
  a, b = torch.randn(rank, 6, generator=generator), torch.randn(5, rank, generator=generator)
  folder.mkdir()
  save_file({KEY.format("A"): a, KEY.format("B"): b}, str(folder / WEIGHTS))
  config = {"r": rank, "lora_alpha": alpha, "target_modules": ["q_proj"]}
  (folder / CONFIG).write_text(json.dumps(config))
  return b @ a, alpha / rank


def test_the_blend_adds_the_weighted_updates(tmp_path: Path) -> None:
  first, s1 = _adapter(tmp_path / "v23", RANK, 4, 1)
  second, s2 = _adapter(tmp_path / "v25", RANK, 8, 2)
  blend([(tmp_path / "v23", 0.7), (tmp_path / "v25", 0.3)], tmp_path / "out")
  state = load_file(str(tmp_path / "out" / WEIGHTS))
  config = json.loads((tmp_path / "out" / CONFIG).read_text())
  update = state[KEY.format("B")] @ state[KEY.format("A")] * config["lora_alpha"] / config["r"]
  assert config["r"] == 2 * RANK
  assert torch.allclose(update, 0.7 * s1 * first + 0.3 * s2 * second, atol=1e-5)


def test_adapters_on_different_layers_are_refused(tmp_path: Path) -> None:
  _adapter(tmp_path / "a", 2, 2, 1)
  _adapter(tmp_path / "b", 2, 2, 2)
  (tmp_path / "b" / CONFIG).write_text(
    json.dumps({"r": 2, "lora_alpha": 2, "target_modules": ["v_proj"]})
  )
  with pytest.raises(ValueError, match="different layers"):
    blend([(tmp_path / "a", 0.5), (tmp_path / "b", 0.5)], tmp_path / "out")
