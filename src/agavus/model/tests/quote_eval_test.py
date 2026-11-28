"""Article-level DEV scoring with synthetic passages and the chat's real decision path."""

import json
from pathlib import Path

import pytest

from agavus.corpus.statutes import STATUTES
from agavus.evals.retrievalset import RetrievalItem
from agavus.model import quote_eval
from agavus.model.__main__ import main
from agavus.model.law_search import Hit
from agavus.model.passages import Extractor
from agavus.model.sft_context import NOT_FOUND
from agavus.model.tests.passages_test import KeywordReranker
from agavus.taxonomy.areas import FAMILIA, MARIA_DA_PENHA

LAW = STATUTES[0]
ARTICLE = f"{LAW.name}, art. 24-A"
NEIGHBOR = f"{LAW.name}, art. 24"
FAMILY_ARTICLE = f"{STATUTES[1].name}, art. 24-A"
OTHER = "https://example.invalid/outra-lei, art. 24-A"


class Articles:
  """Two laws with the same article number and a distracting neighboring article."""

  def hits(self, question: str) -> list[Hit]:
    """Put the gold article last; scores determine what is actually displayed."""
    return [
      Hit(OTHER, "Lei simulada", "24-A", "Texto fictício sobre multas."),
      Hit(f"{LAW.url}, art. 24", LAW.name, "24", "Exemplo sobre bicicletas."),
      Hit(f"{LAW.url}, art. 24-A", LAW.name, "24-A", "Exemplo sobre cores inventadas."),
    ]


def test_cli_counts_primary_citations_and_recall_by_expected_area(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
  items = (
    RetrievalItem("a", "Cores inventadas?", (NEIGHBOR, ARTICLE)),
    RetrievalItem("b", "Texto fictício sobre multas?", (ARTICLE,)),
    RetrievalItem("c", "Nuvens?", (ARTICLE,)),
    RetrievalItem("d", "Cores inventadas?", (FAMILY_ARTICLE,)),
  )
  monkeypatch.setattr(quote_eval, "DEV", items)
  extractor = Extractor(Articles(), KeywordReranker())
  monkeypatch.setattr(quote_eval, "load_extractor", lambda *_: extractor)
  index = tmp_path / "index.db"
  index.touch()
  out = tmp_path / "reports" / "quotes.jsonl"
  assert main(["eval-quotes", "--search", str(index), "--out", str(out)]) == 0
  rows = [json.loads(line) for line in out.read_text().splitlines()]
  assert [row["id"] for row in rows] == [item.id for item in items]
  assert [row["outcome"] for row in rows] == ["correct", "wrong", "deferred", "wrong"]
  assert [row["relevant_rank"] for row in rows] == [2, 3, 3, 0]
  assert [row["cited_ref"] for row in rows] == [ARTICLE, OTHER, None, ARTICLE]
  assert rows[2]["shown"] == NOT_FOUND
  totals = [line.split() for line in capsys.readouterr().out.splitlines()[-3:]]
  assert totals == [
    [FAMILIA.code, "1", "0", "1", "0", "0"],
    [MARIA_DA_PENHA.code, "3", "1", "1", "1", "3"],
    ["all", "4", "1", "2", "1", "3"],
  ]


def test_missing_search_or_reranker_returns_failure_without_a_report(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  monkeypatch.setenv("AGAVUS_DATA_DIR", str(tmp_path))
  index = tmp_path / "absent.db"
  out = tmp_path / "report.jsonl"
  args = ["--search", str(index), "--out", str(out)]
  assert quote_eval.run_eval_quotes(args) == 1
  index.touch()
  assert quote_eval.run_eval_quotes(args) == 1
  assert not out.exists()
