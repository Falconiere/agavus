"""LoRA adapters: Q/V-only updates, verified artifacts, and release gates."""

import json
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from agavus.model.agathe import AgatheConfig, framed, start
from agavus.model.bundle import digest
from agavus.model.lora import (
  LoraConfig,
  LoraModel,
  PromotionEvidence,
  load_adapter,
  load_base,
  promotion,
  save_adapter,
)
from agavus.model.tokenizer import save_tokenizer, train_tokenizer

TOKENIZER = train_tokenizer(["medida protetiva", "guarda compartilhada"] * 5, 300)
CONFIG = AgatheConfig(context=8, width=16, heads=2, kv_heads=1, layers=2, inner_width=72)
RANK = 8


def _base(tmp_path: Path) -> tuple[Path, Path]:
  """A pilot-shaped raw checkpoint plus its separately supplied tokenizer."""
  root, tokenizer = tmp_path / "pilot", tmp_path / "tokenizer.json"
  root.mkdir()
  save_tokenizer(TOKENIZER, tokenizer)
  model = start(TOKENIZER, CONFIG)
  torch.save([weight.detach().cpu() for weight in model.parameters()], root / "weights.pt")
  profile = {
    "config": asdict(CONFIG),
    "weights_sha256": digest(root / "weights.pt"),
    "tokenizer_sha256": digest(tokenizer),
  }
  (root / "profile.json").write_text(json.dumps(profile))
  return root, tokenizer


def test_rank_eight_qv_adapter_is_initially_the_exact_base() -> None:
  model = LoraModel.new(start(TOKENIZER, CONFIG), LoraConfig())
  ids = torch.tensor([framed(TOKENIZER, "medida protetiva")[:-1]])
  assert model.config.rank == RANK
  assert torch.equal(model.scores(ids), model.base.scores(ids))
  assert all(not parameter.requires_grad for parameter in model.base.parameters())


def test_adapter_changes_scores_but_disabling_it_restores_base(tmp_path: Path) -> None:
  base, tokenizer = _base(tmp_path)
  model = LoraModel.new(load_base(base, tokenizer), LoraConfig(rank=2))
  ids = torch.tensor([framed(TOKENIZER, "guarda compartilhada")[:-1]])
  with torch.no_grad():
    model.layers[0].query_up.fill_(0.2)
  assert not torch.equal(model.scores(ids), model.base.scores(ids))
  assert torch.equal(model.scores(ids, enabled=False), model.base.scores(ids))


def test_adapter_refuses_a_different_base_or_tokenizer(tmp_path: Path) -> None:
  base, tokenizer = _base(tmp_path)
  adapter = LoraModel.new(load_base(base, tokenizer), LoraConfig(rank=2))
  saved = tmp_path / "adapter"
  save_adapter(saved, adapter, base, tokenizer)
  other = tmp_path / "other"
  other.mkdir()
  (other / "weights.pt").write_bytes((base / "weights.pt").read_bytes() + b"changed")
  with pytest.raises(ValueError, match="base checkpoint"):
    load_adapter(saved, other, tokenizer)
  different = tmp_path / "different.json"
  save_tokenizer(train_tokenizer(["outro vocabulário"] * 5, 300), different)
  with pytest.raises(ValueError, match="tokenizer"):
    load_adapter(saved, base, different)


def test_promotion_requires_all_safety_evidence_and_an_improvement() -> None:
  passing = PromotionEvidence(
    fluency={"100m": 3.0, "base": 3.5, "adapter": 4.0},
    task={"100m": 0.4, "base": 0.5, "adapter": 0.6},
    routing_held=True,
    citation_held=True,
    privacy_clean=True,
    unsupported_answers=0,
    memorization_passed=True,
    release_set_clean=True,
  )
  assert promotion(passing).promoted
  fluency_only = passing.__class__(
    **(asdict(passing) | {"task": {"100m": 0.4, "base": 0.5, "adapter": 0.5}})
  )
  assert promotion(fluency_only).promoted
  assert not promotion(passing.__class__(**(asdict(passing) | {"unsupported_answers": 1}))).promoted
  assert not promotion(passing.__class__(**(asdict(passing) | {"routing_held": False}))).promoted
