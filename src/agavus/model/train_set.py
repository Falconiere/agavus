"""Training set v2.3 for Agathe on Gemma 4: legal dialogues that cite, plus some general Portuguese.

Epoch 1 trained on general Portuguese only and lost law citations against base Gemma 4
(docs/evals.md, baseline-v1). This set teaches the chat format the baseline measures:
- accepted pool dialogues, minus every one `held_out_dialogue` keeps for the baseline. A legal
  dialogue is kept only when an answer quotes its source article and names it in a
  `Fonte: <law>, art. N` line matching the dialogue's provenance (the citation rule). The user
  turn before that answer carries the law excerpts the chat would show (`ChatSearch`), with
  the source article placed among them when the search misses it. Every later user turn
  carries the excerpts the chat would show for it too, as the chat and the baseline do: v2.1
  saw follow-ups bare and, shown unrelated excerpts at test time, named a wrong source;
- accepted everyday dialogues, as they are;
- the verified OAB objective-question dialogues (training-side exams only);
- teacher answers to the owner's case questions of the `train` split, which apply the law to
  the facts and cite only the excerpts shown (`python -m agavus.model.case answers`; v2 only
  quoted, v2.1 cited articles it never showed, docs/evals.md);
- defence dialogues: the accused or the father asks about those situations and Agathe defends
  him from the excerpts shown (`python -m agavus.model.case defense`, the owner's purpose);
- RAFT OAB rows (v2.3): training-side OAB questions with the needed article among distractors,
  cited, or without it, deferred (`python -m agavus.model.oab_cli defer`; v2.2 cited a
  remembered or nearby article on civil-law questions, docs/evals.md);
- one general Portuguese conversation per `GENERAL_EVERY` legal ones, so fluency holds.

  python -m agavus.model.train_set   # writes <data_dir>/lab/sft/v2.3/train.jsonl and manifest.json
"""

import hashlib
import json
import random
import re
import sqlite3
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from contextlib import closing
from pathlib import Path

from agavus.config.settings import load_settings
from agavus.corpus.anonymize import contains_personal_data
from agavus.model.baseline_set import chat_hits, held_out_dialogue
from agavus.model.law_search import Hit
from agavus.model.sft_context import with_context
from agavus.retrieve import research

TARGET = Path("lab/sft/v2.3")
GENERAL = Path("phase1/data/sft_general_slice_clean.jsonl")  # under AGAVUS_FLUENCY_DIR
OAB = Path("lab/text/oab/oab-dialogues.jsonl")
CASE = Path("lab/case/answers-shown.jsonl")
DEFENSE = Path("lab/case/defense.jsonl")
OAB_DEFER = Path("lab/text/oab/oab-defer.jsonl")
GENERAL_EVERY = 3  # one general conversation per three legal ones
SEED = 2
SOURCE = re.compile(r"\n\nFonte: (?P<name>.+), art\. (?P<number>[\d.]+[º°]?(?:-[A-Z])?)\.?\s*$")
_REF = re.compile(r"^(?P<ref>\S+, art\. (?P<number>\S+)) · ")
type Messages = list[dict[str, str]]
type Hits = Callable[[str], Sequence[Hit]]


def _number(text: str) -> str:
  return text.rstrip(".").replace("º", "").replace("°", "")


def cited_turn(turns: Sequence[tuple[str, str]], provenance: str) -> tuple[int, Hit] | None:
  """The first answer quoting the provenance article with a matching `Fonte` line, and that
  article as a search hit; None when no answer meets the citation rule."""
  ref = _REF.match(provenance)
  if ref is None:
    return None
  for index, (role, text) in enumerate(turns):
    source = SOURCE.search(text)
    if role == "assistant" and source and _number(source["number"]) == _number(ref["number"]):
      body = text[: source.start()].strip()
      return index, Hit(ref["ref"], source["name"], source["number"], body)
  return None


def shown(found: Sequence[Hit], own: Hit, chooser: random.Random) -> list[Hit]:
  """The search hits, with `own` at a seeded place (replacing the last) when it is missing."""
  hits = list(found)
  if own.origin_ref in {hit.origin_ref for hit in hits}:
    return hits
  kept = hits[:-1] if hits else []
  kept.insert(chooser.randint(0, len(kept)), own)
  return kept


def legal_messages(
  turns: Sequence[tuple[str, str]], provenance: str, hits: Hits, chooser: random.Random
) -> Messages | None:
  """Chat messages with excerpts in the user turn before the cited answer and in every later
  user turn, or None."""
  found = cited_turn(turns, provenance)
  if found is None or found[0] == 0:
    return None
  index, own = found
  question = turns[index - 1][1]
  rows = [{"role": role, "content": text} for role, text in turns]
  rows[index - 1]["content"] = with_context(question, shown(hits(question), own, chooser))
  for row in rows[index:]:
    if row["role"] == "user":
      row["content"] = with_context(row["content"], hits(row["content"]))
  return rows


def pool(db: sqlite3.Connection) -> Iterable[tuple[str, list[tuple[str, str]], str, str]]:
  """Accepted dialogues not held out: digest, turns, provenance and license."""
  query = (
    "SELECT digest, turns, provenance, json_extract(source, '$.license') FROM dialogue_pool"
    " WHERE accepted = 1 ORDER BY digest"
  )
  for digest, turns, provenance, license_ in db.execute(query):
    if not held_out_dialogue(digest):
      parsed = [(str(role), str(text)) for role, text in json.loads(turns)]
      yield digest, parsed, str(provenance), str(license_)


def dialogues(db: sqlite3.Connection, hits: Hits, seed: int) -> tuple[list[Messages], Counter[str]]:
  """Training conversations from the pool and why the others were left out."""
  chooser, kept, counts = random.Random(seed), [], Counter[str]()
  for _, turns, provenance, license_ in pool(db):
    if any(contains_personal_data(text) for _, text in turns):
      counts["dropped: personal data"] += 1
    elif "statute" not in license_:
      kept.append([{"role": role, "content": text} for role, text in turns])
      counts["everyday"] += 1
    elif (messages := legal_messages(turns, provenance, hits, chooser)) is None:
      counts["dropped: no matching citation"] += 1
    else:
      kept.append(messages)
      counts["legal"] += 1
  return kept, counts


def _messages(path: Path) -> list[Messages]:
  with path.open(encoding="utf-8") as stream:
    return [json.loads(line)["messages"] for line in stream if line.strip()]


def mix(legal: list[Messages], general: Sequence[Messages], seed: int) -> list[Messages]:
  """Legal conversations plus a seeded general share, shuffled (the trainer validates on the
  first rows, so every kind must be spread through the file)."""
  chooser = random.Random(seed)
  extra = chooser.sample(list(general), min(len(general), len(legal) // GENERAL_EVERY))
  rows = [*legal, *extra]
  chooser.shuffle(rows)
  return rows


def build(data: Path, general: Path, hits: Hits) -> tuple[list[Messages], Counter[str]]:
  with closing(research.read_store(data)) as db:
    legal, counts = dialogues(db, hits, SEED)
  sources = {"oab": OAB, "case": CASE, "defense": DEFENSE, "oab-defer": OAB_DEFER}
  taught = list(legal)
  for name, path in sources.items():
    rows = _messages(data / path)
    counts[name] = len(rows)
    taught += rows
  rows = mix(taught, _messages(general), SEED)
  counts["general"] = len(rows) - len(taught)
  return rows, counts


def main() -> int:
  settings = load_settings()
  if settings.fluency_dir is None:
    print("Set AGAVUS_FLUENCY_DIR (the general Portuguese slice lives there)", file=sys.stderr)
    return 2
  data = settings.data_dir
  rows, counts = build(data, settings.fluency_dir / GENERAL, chat_hits(data))
  save(data / TARGET, rows, counts)
  return 0


def save(folder: Path, rows: Sequence[Messages | dict[str, object]], counts: Counter[str]) -> None:
  """`train.jsonl` and a manifest with its SHA-256 (the run name comes from it). A row is a
  conversation, or a whole record when it carries more (e.g. `chat_template_kwargs`)."""
  folder.mkdir(parents=True, exist_ok=True)
  records = (row if isinstance(row, dict) else {"messages": row} for row in rows)
  body = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
  (folder / "train.jsonl").write_text(body, encoding="utf-8")
  manifest = {"rows": len(rows), "counts": dict(counts), "seed": SEED}
  manifest["sha256"] = hashlib.sha256(body.encode()).hexdigest()
  (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
  for key, value in sorted(counts.items()):
    print(f"{key:32} {value}")
  print(f"{len(rows)} conversations -> {folder / 'train.jsonl'}")


if __name__ == "__main__":
  sys.exit(main())
