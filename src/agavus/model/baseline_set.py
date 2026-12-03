"""Baseline test set v1: held-out questions for scoring Agathe before and after a training round.

Three parts, none of which may ever reach training:
- `oab-written`: written (second-phase) OAB Civil Law questions from exams 44 onward with FGV's
  commented answer, from the held-out FGV pages (`agavus.model.oab.held_out`);
- `case-exam`: questions from the owner's redacted case, only from notes in the case `exam` split;
- `dialogue`: one accepted pool dialogue in ten, chosen by `held_out_dialogue`, which training
  exports must also apply.

`python -m agavus.model.baseline_set` writes `<data_dir>/lab/eval/baseline-v1.jsonl` and the
prompts both models answer, `baseline-v1-prompts.jsonl`: the last user turn carries the law
excerpts the chat would show (`ChatSearch`), in the training format (`sft_context.with_context`),
so the base model and Agathe see exactly the same text.
"""

import hashlib
import json
import re
import sqlite3
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

from agavus.config.settings import load_settings
from agavus.corpus.anonymize import contains_personal_data
from agavus.corpus.storage import CorpusStorage
from agavus.model.chat_search import ChatSearch
from agavus.model.law_search import Hit
from agavus.model.sft_context import with_context
from agavus.retrieve import research
from agavus.retrieve.encoder import load_encoder

VERSION = "baseline-v1"
TARGET = Path("lab/eval/baseline-v1.jsonl")
PROMPTS = Path("lab/eval/baseline-v1-prompts.jsonl")
DIALOGUE_SHARE = 10  # one accepted dialogue in ten is held out
MIN_TURNS = 2  # a question and its answer
ACCEPTED = "accepted = 1 AND json_extract(source, '$.license') LIKE '%statute%'"
_QUESTION = re.compile(r"QUEST[ÃA]O\s*0?(\d)\b")
_PAGE_HEADER = re.compile(
  r"ORDEM DOS ADVOGADOS DO BRASIL.*?(?:P[áa]gina\s*\d+\s*(?:/|de)\s*\d+)", re.S | re.I
)
_FAMILY = re.compile(
  r"(?i)\b(alimentos|guarda|div[óo]rcio|casament|uni[ãa]o est[áa]vel|filh|heran[çc]a|herdeir|"
  r"partilha|invent[áa]rio|sucess|c[ôo]njuge|companheir|doa[çc][ãa]o)"
)
_PENHA = re.compile(r"(?i)11\.340|maria da penha|viol[êe]ncia dom[ée]stica")


@dataclass(frozen=True)
class Item:
  """One held-out question: the conversation so far (ending with the user) and the reference."""

  id: str
  source: str
  area: str
  messages: tuple[tuple[str, str], ...]
  reference: str


def held_out_dialogue(digest: str) -> bool:
  """Whether a dialogue-pool dialogue belongs to the baseline (stable; never train on it)."""
  return int(hashlib.sha256(f"{VERSION}:{digest}".encode()).hexdigest(), 16) % DIALOGUE_SHARE == 0


def _between(text: str, start: str, end: str) -> str:
  head = text.upper().find(start)
  if head < 0:
    return ""
  body = text[head + len(start) :]
  tail = body.upper().find(end)
  return (body if tail < 0 else body[:tail]).strip()


def oab_written(pages: Iterable[dict[str, object]], held: bool = True) -> list[Item]:
  """Questions (not the practical piece) of held-out Civil Law model answers, once each, plus
  any held-out written question about domestic violence; `held=False` reads the training side
  instead (`oab_defer`)."""
  documents: dict[str, list[tuple[int, str]]] = {}
  for page in pages:
    if bool(page.get("held_out")) == held:
      documents.setdefault(str(page["file"]), []).append(
        (int(str(page["page"])), str(page["text"]))
      )
  items: list[Item] = []
  seen: set[str] = set()
  for name, parts in sorted(documents.items()):
    text = _PAGE_HEADER.sub("\n", "\n".join(body for _, body in sorted(parts)))
    if "GABARITO COMENTADO" not in text.upper():
      continue
    civil = "CIVIL" in name.upper()
    pieces = _QUESTION.split(text)
    for number, section in zip(pieces[1::2], pieces[2::2], strict=True):
      statement = _between(section, "ENUNCIADO", "GABARITO COMENTADO")
      reference = _between(section, "GABARITO COMENTADO", "DISTRIBUI")
      key = re.sub(r"\W+", "", statement.casefold())[:300]
      penha = bool(_PENHA.search(statement))
      if not statement or not reference or key in seen or not (civil or penha):
        continue
      seen.add(key)
      area = "M" if penha else "F" if _FAMILY.search(statement) else "civil"
      exam = re.search(r"OAB\s*(\d{2})", name)
      item_id = f"oab{exam.group(1) if exam else 'x'}-{'civil' if civil else 'penal'}-q{number}"
      items.append(Item(item_id, "oab-written", area, (("user", statement),), reference))
  return items


def case_exam(rows: Iterable[dict[str, object]], split: str = "exam") -> list[Item]:
  """Every question of every accepted case situation from one split (the exam by default)."""
  items: list[Item] = []
  situations: Counter[str] = Counter()  # one chunk can yield several situations
  for row in rows:
    if row.get("split") != split:
      continue
    chunk = str(row["chunk"])
    situation = situations[chunk]
    situations[chunk] += 1
    laws = "; ".join(str(law) for law in cast(list[object], row["leis"]))
    for number, question in enumerate(cast(list[dict[str, object]], row["perguntas"])):
      text = f"{row['situacao']}\n\n{question['texto']}"
      item_id = f"case-{chunk}-{situation}-{number}"
      items.append(Item(item_id, "case-exam", str(row["area"]), (("user", text),), laws))
  return items


def dialogues(db: sqlite3.Connection) -> list[Item]:
  """Held-out accepted dialogues: every turn before the last answer, and that answer."""
  items: list[Item] = []
  for digest, turns, provenance in db.execute(
    f"SELECT digest, turns, provenance FROM dialogue_pool WHERE {ACCEPTED} ORDER BY digest"
  ):
    if not held_out_dialogue(digest):
      continue
    messages = tuple((str(role), str(text)) for role, text in json.loads(turns))
    if len(messages) < MIN_TURNS or messages[-1][0] != "assistant":
      continue
    area = "M" if "l11340" in provenance.casefold() else "F"
    items.append(Item(f"dialogue-{digest[:16]}", "dialogue", area, messages[:-1], messages[-1][1]))
  return items


def build(data: Path) -> list[Item]:
  """The whole baseline set from the local store; items with residual personal data are left out."""
  with (data / "lab/text/oab/fgv-pages.jsonl").open(encoding="utf-8") as stream:
    items = oab_written(json.loads(line) for line in stream)
  situations = data / "lab/case/situations.jsonl"
  if situations.exists():
    with situations.open(encoding="utf-8") as stream:
      items += case_exam(json.loads(line) for line in stream)
  with closing(research.read_store(data)) as db:
    items += dialogues(db)
  return [
    item for item in items if not any(contains_personal_data(text) for _, text in item.messages)
  ]


def write(items: Iterable[Item], target: Path) -> None:
  target.parent.mkdir(parents=True, exist_ok=True)
  with target.open("w", encoding="utf-8") as out:
    for item in items:
      out.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")


def read(path: Path) -> Iterator[Item]:
  with path.open(encoding="utf-8") as stream:
    for line in stream:
      row = json.loads(line)
      messages = tuple((str(role), str(text)) for role, text in row["messages"])
      yield Item(row["id"], row["source"], row["area"], messages, row["reference"])


def prompt_row(item: Item, shown: Sequence[Hit]) -> dict[str, object]:
  """One item's chat messages, its last user turn carrying the excerpts shown."""
  *before, (_, question) = item.messages
  turns = [*before, ("user", with_context(question, shown))]
  return {"id": item.id, "messages": [{"role": r, "content": t} for r, t in turns]}


def prompts(items: Iterable[Item], hits: Callable[[str], Sequence[Hit]]) -> list[dict[str, object]]:
  """Chat messages per item, the last user turn with its retrieved law excerpts."""
  return [prompt_row(item, hits(item.messages[-1][1])) for item in items]


def chat_hits(data: Path) -> Callable[[str], Sequence[Hit]]:
  """The law excerpts the chat shows for a question."""
  return ChatSearch(data, data / "store/agathe.db", CorpusStorage(data), load_encoder(data)).hits


def main() -> int:
  data = load_settings().data_dir
  items = build(data)
  write(items, data / TARGET)
  with (data / PROMPTS).open("w", encoding="utf-8") as out:
    for row in prompts(items, chat_hits(data)):
      out.write(json.dumps(row, ensure_ascii=False) + "\n")
  counts: dict[tuple[str, str], int] = {}
  for item in items:
    counts[(item.source, item.area)] = counts.get((item.source, item.area), 0) + 1
  for (source, area), count in sorted(counts.items()):
    print(f"{source:12} {area:6} {count}")
  print(f"{len(items)} items -> {data / TARGET}")
  return 0


if __name__ == "__main__":
  sys.exit(main())
