"""A plausible excerpt with a different citation must always defer."""

import torch

from agavus.model.agathe import Cache, start
from agavus.model.law_search import Hit
from agavus.model.lora import LoraConfig, LoraModel
from agavus.model.lora_eval import _literal
from agavus.model.sft_context import with_context
from agavus.model.tests.lora_test import CONFIG, TOKENIZER


def test_legal_excerpt_requires_the_cited_hit() -> None:
  hit = Hit("fixture", "Lei simulada", "8", "O texto sintético contém uma regra de exemplo.")
  body = "contém uma regra de exemplo."
  visible = with_context("Qual é a regra?", [hit])
  assert _literal(f"{body}\n\nFonte: Lei simulada, art. 8.", [hit], visible)
  assert not _literal(f"{body}\n\nFonte: Lei simulada, art. 9.", [hit], visible)
  assert not _literal(
    "Uma regra inventada neste teste.\n\nFonte: Lei simulada, art. 8.", [hit], visible
  )


def test_legal_excerpt_needs_its_own_visible_heading_and_segment() -> None:
  first = Hit("one", "Lei um", "1", "Outro texto público completo.")
  second = Hit("two", "Lei dois", "2", "Texto comum de quatro palavras.")
  answer = "Texto comum de quatro palavras.\n\nFonte: Lei um, art. 1."
  without_heading = "Texto comum de quatro palavras.\n\nPergunta: Qual é a regra?"
  wrong_segment = with_context("Qual é a regra?", [first, second])
  assert not _literal(answer, [first], without_heading)
  assert not _literal(answer, [first, second], wrong_segment)


def _enabled() -> LoraModel:
  model = LoraModel.new(start(TOKENIZER, CONFIG), LoraConfig())
  with torch.no_grad():
    model.layers[0].query_up.fill_(0.01)
    model.layers[-1].value_up.fill_(-0.02)
  return model


def test_enabled_adapter_cache_matches_a_full_read() -> None:
  model = _enabled()
  with torch.no_grad():
    ids = [7, 11, 19, 30]
    cache: Cache = []
    model.extend(ids[:-1], 0, cache)
    cached = model.extend(ids[-1:], len(ids) - 1, cache)
    whole = model.scores(torch.tensor([ids]))[0, -1]
    torch.testing.assert_close(cached, whole)


def test_enabled_adapter_cache_matches_full_read_after_the_window_rolls() -> None:
  model = _enabled()
  with torch.no_grad():
    ids = [7, 11, 19, 30, 4, 8, 12, 16, 20]
    cache: Cache = []
    for index in range(len(ids) - 1):
      window = ids[max(0, index - CONFIG.context + 1) : index + 1]
      if len(window) == CONFIG.context and index >= CONFIG.context:
        cache.clear()
        cached = model.extend(window, 0, cache)
      else:
        cached = model.extend(window if not cache else [window[-1]], index, cache)
      whole = model.scores(torch.tensor([window]))[0, -1]
      torch.testing.assert_close(cached, whole)
