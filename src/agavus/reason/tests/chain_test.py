"""Tests for verified chains (tests folder, synthetic corpus)."""

from pathlib import Path

from agavus.corpus.httpfixtures import sample_text
from agavus.corpus.storage import CorpusStorage
from agavus.reason.chain import build_chain

QUERY = "ele descumpriu a medida protetiva, o que acontece?"
REQUEST_QUERY = "quero pedir medida protetiva"
SUPPORT_QUERY = "quero revisar os alimentos já fixados porque minha renda mudou"


def _corpus(tmp_path: Path, with_provision: bool) -> CorpusStorage:
  storage = CorpusStorage(tmp_path)
  if with_provision:
    storage.save_text(
      sample_text(
        doc_id="p24a",
        origin_ref="Lei 11.340/2006, art. 24-A",
        text="Descumprir decisão judicial que defere medidas protetivas: pena reclusão.",
      )
    )
  return storage


def _new_rules_corpus(tmp_path: Path, with_provisions: bool) -> CorpusStorage:
  storage = CorpusStorage(tmp_path)
  if with_provisions:
    storage.save_text(
      sample_text(
        doc_id="p19",
        origin_ref="Lei 11.340/2006, art. 19",
        text="As medidas protetivas poderão ser concedidas pelo juiz a pedido da ofendida.",
      )
    )
    storage.save_text(
      sample_text(
        doc_id="c1699",
        origin_ref="Lei 10.406/2002, art. 1.699",
        text="Fixados os alimentos, mudança financeira permite reclamar revisão ao juiz.",
      )
    )
  return storage


def test_complete_chain_with_premise(tmp_path: Path) -> None:
  chain = build_chain(QUERY, _corpus(tmp_path, with_provision=True))
  assert chain is not None
  assert chain.complete
  assert chain.rule_id == "R-24A"
  assert chain.premises[0].ref == "Lei 11.340/2006, art. 24-A"
  assert all(fact.span in QUERY for fact in chain.facts)


def test_broken_chain_without_premise(tmp_path: Path) -> None:
  chain = build_chain(QUERY, _corpus(tmp_path, with_provision=False))
  assert chain is not None
  assert not chain.complete
  assert chain.premises == ()


def test_no_rule_no_chain(tmp_path: Path) -> None:
  assert build_chain("quero pedir divórcio", _corpus(tmp_path, True)) is None


def test_area_filter_blocks_cross_domain_rule(tmp_path: Path) -> None:
  storage = _corpus(tmp_path, with_provision=True)
  assert build_chain(QUERY, storage, area="F") is None
  assert build_chain(QUERY, storage, area="M") is not None


def test_new_rules_require_their_official_premise_and_area(tmp_path: Path) -> None:
  storage = _new_rules_corpus(tmp_path, with_provisions=True)
  protective = build_chain(REQUEST_QUERY, storage, area="M")
  support = build_chain(SUPPORT_QUERY, storage, area="F")
  assert protective is not None
  assert protective.complete
  assert protective.rule_id == "R-19"
  assert protective.premises[0].ref == "Lei 11.340/2006, art. 19"
  assert support is not None
  assert support.complete
  assert support.rule_id == "R-1699"
  assert support.premises[0].ref == "Lei 10.406/2002, art. 1.699"
  assert build_chain(REQUEST_QUERY, storage, area="F") is None
  assert build_chain(SUPPORT_QUERY, storage, area="M") is None


def test_new_rule_defers_when_its_citation_is_missing(tmp_path: Path) -> None:
  chain = build_chain(SUPPORT_QUERY, _new_rules_corpus(tmp_path, with_provisions=False), area="F")
  assert chain is not None
  assert not chain.complete
  assert chain.premises == ()


def test_disputed_fact_never_builds_a_chain(tmp_path: Path) -> None:
  query = "ele descumpriu a medida protetiva, mas diz que não descumpriu"
  assert build_chain(query, _corpus(tmp_path, with_provision=True), area="M") is None
