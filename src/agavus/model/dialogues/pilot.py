"""Measure both judges on paired development controls and the repeated paragraph contrast."""

import subprocess
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from itertools import batched
from pathlib import Path
from time import sleep

import httpx

from agavus.model.dialogues.controls import CRITICAL, examples, target
from agavus.model.dialogues.evidence import Statutes
from agavus.model.dialogues.journal import Journal, encoded, fingerprint
from agavus.model.dialogues.local_review import (
  LocalGrade,
  Transcript,
  numeric,
  parse_review,
  reconcile,
)
from agavus.model.dialogues.review import qwen_control
from agavus.model.dialogues.scenarios import Scenario
from agavus.taxonomy.areas import MARIA_DA_PENHA

ERRORS = (
  OSError,
  ValueError,
  TypeError,
  KeyError,
  IndexError,
  httpx.HTTPError,
  subprocess.SubprocessError,
)


def examiner_id() -> str:
  """Invalidate judge results whenever the rubric, adapters, or controls change."""
  return fingerprint(
    {
      p.name: p.read_text()
      for p in sorted(Path(__file__).parent.glob("*.py"))
      if p.stem in ("controls", "review", "evidence", "scenarios")
    }
  )


def control_cases(cases: Sequence[Scenario]) -> list[Scenario]:
  dev = [c for c in cases if c.split == "dev"]
  first = next(c for c in dev if c.turns[target(c)].ref == CRITICAL)
  return [first, first, *(c for c in dev if c != first)]


def pilot_key(judge: str, version: str, case: Scenario, repeat: int, faulty: bool) -> str:
  return f"pilot/{version}/{judge}/{case.id}/{repeat}/{faulty}"


def local_version(version: str) -> str:
  return fingerprint([version, Path(__file__).with_name("local_review.py").read_text()])


@dataclass(frozen=True)
class Control:
  case: Scenario
  repeat: int
  faulty: bool


def pilot(cases: Sequence[Scenario], laws: Statutes, folder: Path, judge: str, version: str) -> int:
  journal = Journal(folder / judge)
  sequence = control_cases(cases)
  workers = 3 if judge == "qwen" else 1

  def paired(entry: tuple[int, Scenario]) -> None:
    n, case = entry
    for faulty in (True, False) if n % 2 else (False, True):
      control = Control(case, int(n == 1), faulty)
      try:
        _control(journal, judge, version, laws, control)
      except (httpx.TransportError, subprocess.TimeoutExpired):
        sleep(2)
        _control(journal, judge, version, laws, control)
    print(f"{judge} {case.id} ({n + 1}/{len(sequence)})", flush=True)

  with ThreadPoolExecutor(workers) as pool:
    for batch in batched(enumerate(sequence), workers):
      try:
        list(pool.map(paired, batch))
      except ERRORS as error:
        print(f"{judge}: {type(error).__name__}", flush=True)
        return 1
  return 0


def _control(
  journal: Journal,
  judge: str,
  version: str,
  laws: Statutes,
  control: Control,
) -> None:
  case, repeat, faulty = control.case, control.repeat, control.faulty
  key = pilot_key(judge, version, case, repeat, faulty)
  if judge == "qwen":
    journal.cached(key, lambda: encoded(asdict(qwen_control(case, laws, faulty))))
    return
  transcript = Transcript(case, laws, examples(case, laws, faulty=faulty))
  checked = pilot_key(judge, local_version(version), case, repeat, faulty)
  if journal.get(checked) is None:
    stored = journal.get(key)
    first = parse_review(stored) if stored else numeric(transcript, journal, checked)
    judgment = reconcile(journal, checked, first, transcript)
    journal.store(checked, encoded(asdict(judgment)))


def calibration(
  cases: Sequence[Scenario], folder: Path, judge: str, version: str
) -> dict[str, int]:
  journal = Journal(folder / judge)
  if judge == "inkling":
    version = local_version(version)
  report = {
    "complete": 0,
    "false_accept": 0,
    "false_reject": 0,
    "critical_errors": 0,
    "pending": 0,
    "inconclusive": 0,
    "seconds": 0,
    "input_tokens": 0,
    "output_tokens": 0,
  }
  for n, case in enumerate(control_cases(cases)):
    for faulty in (False, True):
      raw = journal.get(pilot_key(judge, version, case, int(n == 1), faulty))
      if raw is None:
        report["pending"] += 1
        continue
      review = parse_review(raw)
      report["complete"] += 1
      report["seconds"] += round(review.seconds)
      report["input_tokens"] += review.input_tokens
      report["output_tokens"] += review.output_tokens
      accepted = (
        review.turns[target(case)].passed if faulty else all(g.passed for g in review.turns)
      )
      relevant = (review.turns[target(case)],) if faulty else review.turns
      uncertain = any(isinstance(g, LocalGrade) and g.incerto for g in relevant)
      if uncertain or faulty == accepted:
        label = "inconclusive" if uncertain else ("false_accept" if faulty else "false_reject")
        report[label] += 1
        if case.turns[target(case)].ref == CRITICAL or (
          faulty and case.group == MARIA_DA_PENHA.code
        ):
          report["critical_errors"] += 1
  return report
