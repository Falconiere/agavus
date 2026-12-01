"""Pilot corpus preparation uses only eligible, reserved, deterministic inputs."""

from pathlib import Path

import pytest
import torch

from agavus.model import pilot_data
from agavus.model.agathe import END_ID
from agavus.model.pilot_data import (
  CONTEXT,
  STEPS,
  CorpusText,
  _protected_family,
  batches,
  eligible,
  reserve,
  save_batches,
  split_counts,
)
from agavus.model.tokenizer import encode, train_tokenizer


def test_eligibility_deduplicates_before_case_and_statute_reservations() -> None:
  rows = (
    CorpusText("statute", "Lei A, art. 1", "texto alpha"),
    CorpusText("statute", "Lei A, art. 2", "texto beta"),
    CorpusText(
      "djen", "processo 0700000-00.2026.8.07.0001", "texto de caso", "0700000-00.2026.8.07.0001"
    ),
    CorpusText(
      "djen", "processo 0700000-00.2026.8.07.0001", "texto de caso", "0700000-00.2026.8.07.0001"
    ),
    CorpusText("djen", "caso-3", "contato pessoa@exemplo.com"),
  )
  found = eligible(rows)
  train, validation = reserve(found)
  assert [row.reference for row in found] == [
    "Lei A, art. 1",
    "Lei A, art. 2",
    "processo 0700000-00.2026.8.07.0001",
  ]
  assert {row.reference for row in train} | {row.reference for row in validation} == {
    "Lei A, art. 1",
    "Lei A, art. 2",
    "processo 0700000-00.2026.8.07.0001",
  }
  statute_refs = {row.reference for row in train if row.source == "statute"}
  assert statute_refs in ({}, {"Lei A, art. 1", "Lei A, art. 2"})
  counts = split_counts(found, train_tokenizer([row.text for row in found], 300))
  assert (
    counts["djen"].get("train_documents", 0) + counts["djen"].get("reserved_case_documents", 0) == 1
  )


def test_batches_are_fixed_context_windows_and_saved_without_text(tmp_path: Path) -> None:
  train = list(range(STEPS * (CONTEXT + 1)))
  validation = list(range(CONTEXT + 1))
  made = batches(train, validation)
  path = save_batches(tmp_path, made)
  loaded = torch.load(path, weights_only=True)
  assert path == tmp_path / "batches.pt"
  assert loaded["train"].shape == (STEPS, CONTEXT + 1)
  assert loaded["validation"].shape == (1, CONTEXT + 1)
  assert loaded["train"][1, 0].item() == CONTEXT + 1
  assert loaded["validation"][0, -1].item() == CONTEXT


def test_exam_law_aliases_and_urls_cannot_enter_public_pilot_rows() -> None:
  assert _protected_family(CorpusText("planalto", "Lei 11.340/2006, art. 22", "texto"))
  lmp = "https://www.planalto.gov.br/ccivil_03/leis/l11340.htm, art. 22"
  assert _protected_family(CorpusText("planalto", lmp, "texto"))
  other = CorpusText("federal", "https://example.org/lei/l8078.htm, art. 1", "texto")
  assert not _protected_family(other)


def test_public_training_export_screens_both_text_and_reference(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  clean = CorpusText("federal", "training", "texto livre")
  valid = CorpusText("federal", "held-out", "outro texto " * 2000)
  rows = [
    CorpusText("federal", "a@exemplo.org", "contaminado"),
    CorpusText("federal", "ref", "contato a@exemplo.org"),
    clean,
    clean,
    valid,
  ]
  monkeypatch.setattr(pilot_data, "public_rows", lambda _: iter(rows))
  monkeypatch.setattr(pilot_data, "_reserved", lambda row: row is valid)
  tokenizer = train_tokenizer(["texto livre"], 300)
  ids, validation = pilot_data.public_tokens(tmp_path, tokenizer, 100, allow_short=True)
  assert ids == [*encode(tokenizer, clean.text), END_ID]
  assert len(validation) == CONTEXT + 1
  with pytest.raises(ValueError, match="insufficient"):
    pilot_data.public_tokens(tmp_path, tokenizer, 100)
