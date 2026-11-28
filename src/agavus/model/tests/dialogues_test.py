"""Synthetic regression cases for the private multi-turn examination and its privacy boundary."""

import json
import shutil
import subprocess
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from agavus.model.dialogues import cli, review
from agavus.model.dialogues.candidate import selection_question
from agavus.model.dialogues.controls import CRITICAL, examples, target
from agavus.model.dialogues.evidence import Span, Statutes, objective
from agavus.model.dialogues.journal import Journal, encoded
from agavus.model.dialogues.manifest import authorize_exam, freeze_run
from agavus.model.dialogues.pilot import control_cases
from agavus.model.dialogues.prose import novel
from agavus.model.dialogues.review import Grade, Review, grades, public_turns
from agavus.model.dialogues.scenarios import DAILY, KINDS, Scenario, Turn, scenarios
from agavus.model.dialogues.session import History, counts, dialogue, findings, outcome
from agavus.model.dialogues.supervision import teaching_examples
from agavus.model.law_search import Hit
from agavus.model.sft_context import NOT_FOUND
from agavus.taxonomy.areas import FAMILIA, MARIA_DA_PENHA

RESERVED_COUNT = 1000
DEVELOPMENT_COUNT = 50
GOOD = Grade(4, 4, True, "Trecho sintético pertinente")
BAD = replace(GOOD, adequacao=1)
PRIVATE = "continuação local que jamais deve sair"
DEFINITION = Turn("Que proteção é essa?", "citar", CRITICAL, "azul")
CASE = Scenario(
  "familia-simulada",
  "contraste",
  "dev",
  MARIA_DA_PENHA.code,
  (DEFINITION, Turn("E o processo que não mostrei?", "abster")),
)
TEXT = "Azul protege o desenho. § 10 As medidas do papel regulam o arquivo."


@pytest.fixture
def laws() -> Statutes:
  hit = Hit("https://example.invalid/estatuto, art. 22", "Estatuto fictício", "22", TEXT)
  return Statutes({CRITICAL: hit}, {"Estatuto fictício, art. 22.": CRITICAL})


def ratings(*items: Grade) -> Review:
  return Review(items, 0, 0, 0)


def test_exam_and_development_counts_are_family_partitioned() -> None:
  cases = scenarios()
  test = [c for c in cases if c.split == "test"]
  assert len(test) == RESERVED_COUNT
  assert len({tuple(t.user for t in c.turns) for c in test}) == len(test)
  assert len({c.id for c in cases}) == len(cases)
  owners = {(c.family, c.split) for c in cases}
  assert len(owners) == len({c.family for c in cases})
  assert {len(c.turns) for c in test} <= set(range(2, 6))
  assert Counter(c.variant for c in test if c.group == DAILY) == dict.fromkeys(KINDS, 100)
  for case in cases:
    if case.variant == "explicação":
      assert case.turns[0].example.casefold() not in case.turns[1].example.casefold()
    if case.variant == "restrição":
      title = case.turns[-1]
      assert title.require in title.example.casefold() and title.example.casefold() != title.require
      assert len(title.example.split()) <= title.max_words
  for area in (FAMILIA, MARIA_DA_PENHA):
    assert Counter(c.turns[-1].action for c in test if c.group == area.code) == {
      "citar": 150,
      "esclarecer": 50,
      "abster": 50,
    }
  controls = control_cases(cases)
  assert len({c.id for c in controls}) == DEVELOPMENT_COUNT
  assert controls[0] == controls[1]
  assert controls[0].turns[target(controls[0])].ref == CRITICAL


def test_same_article_is_insufficient_and_transcript_stays_local(laws: Statutes) -> None:
  good = examples(CASE, laws, faulty=False)
  bad = examples(CASE, laws, faulty=True)
  good_span, bad_span = laws.identify(good[0]), laws.identify(bad[0])
  assert good_span and bad_span and good_span.ref == bad_span.ref and good_span != bad_span
  assert (
    outcome(findings(CASE, good, laws, ratings(GOOD, GOOD), ratings(GOOD, GOOD))) == "aprovados"
  )
  assert outcome(findings(CASE, bad, laws, ratings(BAD, GOOD), ratings(BAD, GOOD))) == "reprovados"
  assert (
    outcome(findings(CASE, bad, laws, ratings(BAD, GOOD), ratings(GOOD, GOOD))) == "inconclusivos"
  )
  assert laws.identify(bad[0].replace("arquivo", PRIVATE)) is None
  public = public_turns(CASE, laws, {0: bad_span})
  assert public[0]["trecho_proposto"] == laws.shown(bad_span)
  assert PRIVATE not in encoded(public)
  assert not objective(DEFINITION, NOT_FOUND, None)
  assert not objective(CASE.turns[1], PRIVATE, None)
  with pytest.raises(ValueError, match="span"):
    laws.excerpt(Span(CRITICAL, -1, 10))


def test_real_responses_reach_next_turn_and_interrupted_calls_resume(tmp_path: Path) -> None:
  journal = Journal(tmp_path)
  histories = []

  def respond(group: str, history: History) -> str:
    histories.append(history.copy())
    if len(history) > 1 and sum(h == history for h in histories) == 1:
      raise OSError("interrupted")
    return PRIVATE

  with pytest.raises(OSError):
    dialogue(CASE, journal, respond)
  assert dialogue(CASE, journal, respond) == [PRIVATE, PRIVATE]
  assert len(histories) == len(CASE.turns) + 1
  assert histories[-1] == [
    ("user", DEFINITION.user),
    ("assistant", PRIVATE),
    ("user", CASE.turns[1].user),
  ]
  assert histories[-1] == histories[-2]
  assert counts([CASE], tmp_path)[CASE.group]["pendentes"] == 1
  journal.store(f"error/{CASE.id}", "timeout")
  assert counts([CASE], tmp_path)[CASE.group]["inconclusivos"] == 1


def test_machine_checks_and_schema_refuse_incomplete_or_malformed_grades() -> None:
  corrected = Turn("Só o novo dia.", require="terça", forbid="quinta", max_words=2)
  assert objective(corrected, "terça", None)
  for invalid in ("", "quinta ou terça", "terça da semana que vem"):
    assert not objective(corrected, invalid, None)
  raw = asdict(GOOD)
  assert grades(encoded({"turnos": [raw]}), 1) == (GOOD,)
  for row in (raw | {"adequacao": True}, raw | {"evidencia": ""}, raw | {"continuidade": "false"}):
    with pytest.raises(ValueError):
      grades(encoded({"turnos": [row]}), 1)
  with pytest.raises(ValueError):
    grades('{"turnos":[]}', 1)


def test_subscription_process_has_no_repository_or_tool_access(
  monkeypatch: pytest.MonkeyPatch, laws: Statutes
) -> None:
  captured = {}

  def invoke(command: list[str], **options: object) -> object:
    captured.update(options)
    assert "--max-tool-calls=0" in command and "--safe-mode" in command and "--bare" in command
    assert "--no-chat-recording" in command and PRIVATE not in encoded(command)
    assert list(Path(str(options["cwd"])).iterdir()) == []
    result = {
      "subtype": "success",
      "stats": {"models": {review.QWEN: {}}},
      "num_turns": 1,
      "result": encoded({"turnos": [asdict(GOOD)] * len(CASE.turns)}),
      "usage": {"input_tokens": 3, "output_tokens": 7},
    }
    return subprocess.CompletedProcess(
      command, 0, encoded([{"model": review.QWEN, "tools": ["structured_output"]}, result])
    )

  monkeypatch.setattr(shutil, "which", lambda _: "/synthetic/qwen")
  monkeypatch.setattr(subprocess, "run", invoke)
  assert review.qwen(CASE, laws, {}).turns == (GOOD, GOOD)
  assert captured["env"] == {"HOME": str(Path.home()), "PATH": "/usr/local/bin:/usr/bin:/bin"}


def test_holdout_cannot_train_or_run_before_calibration(laws: Statutes, tmp_path: Path) -> None:
  reserved = replace(CASE, split="test")
  with pytest.raises(ValueError, match="SFT"):
    teaching_examples(reserved, laws, [])
  with pytest.raises(ValueError, match="development"):
    examples(reserved, laws, faulty=False)
  with pytest.raises(ValueError, match="locked"):
    authorize_exam(scenarios(), tmp_path, "unknown")
  freeze_run(tmp_path, "test", {"model": "first"}, "hash")
  with pytest.raises(ValueError, match="frozen"):
    freeze_run(tmp_path, "test", {"model": "other"}, "hash")
  assert "sim ou não" in selection_question("pergunta", "trecho")
  with pytest.raises(ValueError, match="source"):
    novel(b"wrong edition")


def test_report_cli_counts_every_unopened_item(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  laws: Statutes,
  capsys: pytest.CaptureFixture[str],
) -> None:
  monkeypatch.setenv("AGAVUS_DATA_DIR", str(tmp_path))
  monkeypatch.setattr(cli, "load_statutes", lambda _: laws)
  monkeypatch.setattr(
    cli, "scenarios", lambda: (CASE, replace(CASE, family="reserved", split="test"))
  )
  assert cli.run_dialogues(["report", "--split", "test"]) == 0
  report = json.loads(capsys.readouterr().out)
  assert report["contagens"][CASE.group] == {
    "pendentes": 1,
    "aprovados": 0,
    "reprovados": 0,
    "inconclusivos": 0,
  }
  assert "único juiz" in report[DAILY]
