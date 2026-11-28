"""Exercise the candidate, training, public snapshot and judge calibration on synthetic data."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from agavus.model.agathe import start
from agavus.model.dialogues import comparison, local_review, snapshot
from agavus.model.dialogues.candidate import AgatheRanker, Candidate
from agavus.model.dialogues.controls import CRITICAL
from agavus.model.dialogues.evidence import Statutes
from agavus.model.dialogues.journal import Journal, encoded
from agavus.model.dialogues.local_review import Transcript, parse_review
from agavus.model.dialogues.review import Grade
from agavus.model.dialogues.scenarios import Scenario, Turn
from agavus.model.dialogues.session import constraints, findings, outcome
from agavus.model.dialogues.supervision import (
  MAX_COPIES,
  mixed,
  paragraph_contrasts,
  teaching_examples,
)
from agavus.model.law_search import Hit
from agavus.model.passages import Extractor
from agavus.model.tests.agathe_test import CONFIG
from agavus.model.tests.dialogues_test import CASE, GOOD, TEXT, ratings
from agavus.model.tests.passages_test import KeywordReranker
from agavus.model.tokenizer import train_tokenizer


def _sources() -> Statutes:
  hit = Hit("https://example.invalid/a", "Diploma simulado", "22", TEXT)
  return Statutes({CRITICAL: hit}, {"Diploma simulado, art. 22.": CRITICAL})


def test_proposed_ranking_and_supervision_use_the_same_question() -> None:
  laws = _sources()
  other = Turn("E o mapa verde?", "citar", "Outra lei, art. 1", "verde")
  laws.articles[other.ref] = Hit("https://example.invalid/b", "Outra lei", "1", "O mapa é verde.")
  examples = teaching_examples(CASE, laws, [other])
  positives = [c for c in examples if c.source == "synthetic:passage"]
  assert {c.turns[-1][1] for c in positives} == {"sim", "não"}
  assert all(CASE.turns[0].user in c.turns[0][1] for c in positives)
  assert any(c.source == "synthetic:action" for c in examples)
  tokens = train_tokenizer(["sim não sim não", "sim", "não"] * 10, 350)
  model = start(tokens, CONFIG)
  scores = AgatheRanker(model).scores("Azul?", [TEXT])
  assert len(scores) == 1 and torch.isfinite(torch.tensor(scores)).all()


def test_same_article_contrasts_quote_only_the_labeled_clause() -> None:
  hit = Hit("https://example.invalid/x", "Lei simulada", "3", "I - moradia. II - transporte.")
  prompts = [("I -", "Onde fala de casa?"), ("II -", "E sobre o trajeto?")]
  rows = paragraph_contrasts(hit, prompts)
  assert [row.turns[-1][1] for row in rows] == ["sim", "não", "não", "sim"]
  for row in rows:
    begin, end = map(int, row.origin_ref.rsplit(" · ", 1)[1].split(":"))
    assert hit.text[begin:end] in row.turns[0][1]
    assert ("moradia." in row.turns[0][1]) != ("transporte." in row.turns[0][1])
  with pytest.raises(ValueError, match="ordered"):
    paragraph_contrasts(hit, list(reversed(prompts)))


def test_authored_rows_repeat_at_most_max_copies_and_everyday_rows_once() -> None:
  laws = _sources()
  authored = teaching_examples(CASE, laws, [])
  legacy = [replace(authored[0], source="rules:article:context")] * 1000
  daily = [replace(authored[0], source="teacher:maritaca-S5:everyday")]
  rows = mixed(legacy, authored, daily)
  assert len(rows) == len(legacy) + len(daily) + MAX_COPIES * len(authored)
  assert mixed(legacy[:1], authored) == [legacy[0], *authored]


class Finder:
  def hits(self, question: str) -> list[Hit]:
    return list(_sources().articles.values())


def test_comparison_freezes_identical_candidates_and_runs_only_dev(tmp_path: Path) -> None:
  model = start(train_tokenizer(["sim", "não"] * 10, 350), CONFIG)
  case = Scenario("cor", "citar", "dev", "simulada", CASE.turns)
  baseline = Candidate(model, Extractor(Finder(), KeywordReranker()), "chat")
  result = comparison.compare([case], _sources(), baseline, tmp_path)
  assert set(result) == {"agathe", "bge"}
  assert all(sum(arm.values()) == 1 for arm in result.values())
  assert Journal(tmp_path).get("hits/cor/citar/0") is not None


def test_reconciliation_keeps_raw_scores_and_a_turn_specific_decision(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  calls = []

  def decide(transcript: Transcript, index: int, evidence: str) -> str:
    assert transcript.case == CASE and index == 0
    calls.append(evidence)
    return encoded(["não", 0.5, 10, 2])

  monkeypatch.setattr(local_review, "_assessment", decide)
  journal = Journal(tmp_path)
  first = ratings(GOOD)
  transcript = Transcript(CASE, _sources(), [TEXT])
  checked = local_review.reconcile(journal, "example", first, transcript)
  assert checked.turns[0].adequacao == GOOD.adequacao and not checked.turns[0].passed
  assert local_review.reconcile(journal, "example", first, transcript) == checked
  assert calls == [GOOD.evidencia]
  assert parse_review(encoded(asdict(checked))) == checked


def test_number_spellings_and_same_article_disjoint_quote() -> None:
  turn = Turn("Confirma?", require="duas da tarde", forbid="dez horas", max_words=4)
  assert constraints(turn, "Às 14h.", None)
  assert not constraints(turn, "10h ou 14h?", None)
  formal = Grade(3, 4, True, "Fórmula oficial de abstenção pertinente.")
  assert local_review.accepted(formal, everyday=False)
  assert not local_review.accepted(formal, everyday=True)
  laws = _sources()
  wrong_quote = TEXT[TEXT.index("§") :] + "\n\nFonte: Diploma simulado, art. 22."
  answers = [wrong_quote, laws.exemplar(CASE.turns[1])]
  assert (
    outcome(findings(CASE, answers, laws, ratings(GOOD, GOOD), ratings(GOOD, GOOD))) == "reprovados"
  )


def test_same_key_concurrent_calls_compute_once(tmp_path: Path) -> None:
  journal = Journal(tmp_path)
  calls = []

  def request() -> str:
    calls.append(True)
    return "resultado"

  with ThreadPoolExecutor(3) as pool:
    results = list(pool.map(lambda _: journal.cached("mesmo", request), range(6)))
  assert results == ["resultado"] * 6 and calls == [True]


def test_empty_snapshot_refuses_missing_domain_statutes(tmp_path: Path) -> None:
  with pytest.raises(ValueError, match="statutes"):
    snapshot._indexes(tmp_path, tmp_path)


def test_malformed_judge_response_retries_only_missing_turns_with_history(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  attempts = []
  transcript = Transcript(CASE, _sources(), ["uma resposta anterior", "outra resposta"])
  journal = Journal(tmp_path)

  def batch(item: Transcript) -> str:
    attempts.append(-1)
    return "focused"

  def focused(item: Transcript, index: int) -> str:
    attempts.append(index)
    if index == 1:
      assert item.context(index) == [(CASE.turns[0].user, transcript.answers[0])]
      if attempts.count(index) == 1:
        raise OSError("interrupted")
    return encoded([asdict(GOOD), 1.0, 3, 1])

  monkeypatch.setattr(local_review, "_batch", batch)
  monkeypatch.setattr(local_review, "_focused", focused)
  with pytest.raises(OSError):
    local_review.numeric(transcript, journal, "case")
  assert local_review.numeric(transcript, journal, "case").turns == (GOOD, GOOD)
  assert attempts == [-1, 0, 1, 1]


def test_citation_confirmation_judges_sufficiency_independently(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  seen: list[str] = []

  def judge(instruction: str, limit: int) -> local_review.Response:
    seen.append(instruction)
    return local_review.Response("SIM", 0.01, 10, 1, True)

  monkeypatch.setattr(local_review, "_ask", judge)
  transcript = Transcript(CASE, _sources(), [TEXT, "outra resposta"])
  local_review._assessment(transcript, 0, "comentário privado da primeira avaliação")
  assert "comentário privado" not in seen[0]
  assert "somente quando o pedido exigir todos os itens" in seen[0]
  assert CASE.turns[0].user in seen[0] and TEXT in seen[0]


@pytest.mark.parametrize(
  ("first", "complete", "expected"), [("...", False, "não"), ("INCERTO", True, "incerto")]
)
def test_incomplete_confirmation_retries_but_genuine_uncertainty_counts(
  first: str, complete: bool, expected: str, monkeypatch: pytest.MonkeyPatch
) -> None:
  calls: list[str] = []

  def judge(
    instruction: str, limit: int, schema: dict[str, object] | None = None
  ) -> local_review.Response:
    calls.append(instruction)
    if schema is None:
      return local_review.Response(first, 1, 2, 3, complete)
    assert calls[0] in instruction and "incerto" in str(schema)
    return local_review.Response('{"decisao":"não"}', 4, 5, 6, True)

  monkeypatch.setattr(local_review, "_ask", judge)
  transcript = Transcript(CASE, _sources(), [TEXT, "outra resposta"])
  assert local_review._assessment(transcript, 0, "") == encoded(
    [expected, 1, 2, 3] if complete else [expected, 5, 7, 9]
  )
