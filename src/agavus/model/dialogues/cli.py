"""Run the private dialogue experiment through python -m agavus.model dialogues."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import torch

from agavus.config.settings import load_settings
from agavus.model.chat_search import load_extractor
from agavus.model.checkpoint import load_checkpoint
from agavus.model.dialogues.candidate import Candidate
from agavus.model.dialogues.comparison import compare
from agavus.model.dialogues.evidence import Statutes, load_statutes
from agavus.model.dialogues.journal import Journal, encoded, fingerprint
from agavus.model.dialogues.manifest import (
  authorize_exam,
  configuration,
  freeze_run,
  judge_versions,
  suite,
)
from agavus.model.dialogues.pilot import ERRORS, calibration, examiner_id, pilot
from agavus.model.dialogues.public_catalog import Catalog
from agavus.model.dialogues.scenarios import DAILY, Scenario, scenarios
from agavus.model.dialogues.session import RunFiles, counts, run_cases
from agavus.model.dialogues.snapshot import frozen_extractor
from agavus.model.dialogues.supervision import prepare
from agavus.model.federal import save_bytes
from agavus.model.law_search import SEARCH_FILE
from agavus.model.report import THREADS
from agavus.model.sft import load_conversations
from agavus.model.tokenizer import TOKENIZER_FILE

BASELINE = "q-chat-context-v2-100m"
BUNDLE = Path("lab/export/bundles/texts-planalto-djen.json")


def _args(arguments: Sequence[str], data: Path) -> argparse.Namespace:
  parser = argparse.ArgumentParser(prog="python -m agavus.model dialogues")
  parser.add_argument(
    "action",
    choices=("freeze", "pilot", "prepare", "compare", "answer", "evaluate", "report", "select"),
  )
  parser.add_argument("--judge", choices=("inkling", "qwen"), default="inkling")
  parser.add_argument("--split", choices=("dev", "test"), default="dev")
  parser.add_argument("--run", type=Path, default=data / "lab/runs" / BASELINE)
  parser.add_argument("--bundle", type=Path, default=data / BUNDLE)
  parser.add_argument("--legal", choices=("chat", "agathe", "bge"), default="chat")
  parser.add_argument(
    "--everyday", type=Path, help="teacher everyday dialogues for prepare (teach-everyday)"
  )
  return parser.parse_args(arguments)


def _active(folder: Path) -> Path:
  pointer = folder / "active.json"
  if pointer.exists():
    return folder / "reviews" / str(json.loads(pointer.read_text()))
  return folder


def _report(
  cases: Sequence[Scenario], folder: Path, run: Path, split: str, legal: str
) -> dict[str, object]:
  subset = [c for c in cases if c.split == split]
  active = _active(folder / split / run.name / legal)
  records = Journal(active)
  audit = []
  for case in subset:
    raw = records.get(f"audit/{case.id}")
    error = records.get(f"error/{case.id}")
    if raw or error:
      audit.append(
        encoded(
          {
            "id": case.id,
            "grupo": case.group,
            "turnos": json.loads(raw) if raw else [],
            "erro": None if raw else error,
          }
        )
      )
  evidence = folder / f"evidence-{split}-{run.name}-{legal}.jsonl"
  save_bytes(evidence, "".join(line + "\n" for line in audit).encode())
  return {
    "avaliação": "automatizada",
    "split": split,
    "checkpoint": run.name,
    "modo_jurídico": legal,
    DAILY: "Inkling foi o único juiz do texto final.",
    "contagens": counts(subset, active),
    "evidência_por_turno": evidence.name,
    "controles": {j: calibration(cases, folder, j, examiner_id()) for j in ("inkling", "qwen")},
  }


def _execute(
  options: argparse.Namespace, data: Path, folder: Path, cases: Sequence[Scenario], laws: Statutes
) -> int:
  split, legal, run = options.split, options.legal, options.run
  subset = [c for c in cases if c.split == split]
  setup = configuration(data, run, legal)
  root = folder / split / run.name / legal
  location = root / "reviews" / fingerprint(setup)
  manifest = suite(cases, laws)
  identifier = fingerprint(manifest)
  registry = Journal(folder)
  if options.action in ("select", "compare") and split != "dev":
    raise ValueError("selection and paired comparison require development")
  if split == "test":
    authorize_exam(cases, folder, examiner_id())
    registry.freeze(f"pilot/{examiner_id()}", judge_versions() | {"suite": identifier})
    if registry.get("selected-dev-configuration") != encoded(setup):
      raise ValueError("select the evaluated checkpoint on development first")
    registry.freeze("reserved-model", setup)
  freeze_run(location, split, setup, identifier)
  save_bytes(root / "active.json", encoded(location.name).encode())
  transcripts = Journal(
    root
    / "transcripts"
    / fingerprint(
      {k: setup[k] for k in ("weights_and_search", "generation_code", "legal", "embeddings")}
      | {"planalto_index": setup["planalto_index"]}
    )
  )

  if options.action == "select":
    totals = counts(subset, location)
    if any(row["pendentes"] for row in totals.values()) or not any(
      row["aprovados"] + row["reprovados"] for row in totals.values()
    ):
      raise ValueError("selection requires complete development results")
    registry.freeze("selected-dev-configuration", setup)
    return 0
  torch.set_num_threads(THREADS)
  model = load_checkpoint(run, options.bundle, data / TOKENIZER_FILE, data)
  extractor = (
    frozen_extractor(data, folder / "reserved-search")
    if split == "test"
    else load_extractor(data, data / SEARCH_FILE)
  )
  if extractor is None:
    raise ValueError("install the pinned chat reranker")
  candidate = Candidate(model, extractor, legal)
  if options.action == "compare":
    print(compare(subset, laws, Candidate(model, extractor, "chat"), location / "paired"))
    return 0
  judge_id = fingerprint([setup["judges"], setup["local_judgment"], identifier])
  catalog = folder / "reserved-search/planalto.db" if split == "test" else data / SEARCH_FILE
  return run_cases(
    subset,
    RunFiles(
      location,
      transcripts,
      Journal(folder / split / "judge-calls" / judge_id),
      Catalog(data, catalog),
    ),
    laws,
    candidate.respond,
    answers_only=options.action == "answer",
  )


def run_dialogues(arguments: Sequence[str]) -> int:
  data = load_settings().data_dir
  folder = data / "lab/dialogues"
  options = _args(arguments, data)
  try:
    cases, laws = scenarios(), load_statutes(data)
    manifest = suite(cases, laws)
    registry = Journal(folder)
    registry.freeze("suite", manifest)
    if options.action == "freeze":
      save_bytes(folder / "scenarios.json", (encoded(manifest) + "\n").encode())
      print(f"Frozen scenarios: {fingerprint(manifest)}")
    elif options.action == "pilot":
      registry.freeze(f"pilot/{examiner_id()}", judge_versions() | {"suite": fingerprint(manifest)})
      return pilot(cases, laws, folder, options.judge, examiner_id())
    elif options.action == "prepare":
      everyday = load_conversations(options.everyday) if options.everyday else []
      print(prepare(cases, laws, data, folder / "sft", everyday))
    elif options.action == "report":
      report = _report(cases, folder, options.run, options.split, options.legal)
      output = json.dumps(report, indent=2, ensure_ascii=False)
      name = f"report-{options.split}-{options.run.name}-{options.legal}.json"
      save_bytes(folder / name, (output + "\n").encode())
      print(output)
    else:
      return _execute(options, data, folder, cases, laws)
  except ERRORS as error:
    print(f"dialogues: {error}")
    return 1
  return 0
