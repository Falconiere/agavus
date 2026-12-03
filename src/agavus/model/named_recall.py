"""Search recall: the articles a reference cites, found among the excerpt labels shown.

A reference cites an article law first ("Lei nº 10.406, de 10 de janeiro de 2002, art. 1.727",
case and dialogue references) or law after ("Art. 497, parágrafo único, do CPC", OAB answers).
When a reference has law-first citations only those count: dialogue references quote whole
articles, and the articles those quote are not what the answer needs. An article counts as
found when an excerpt label has its number and, where the reference names the law, that law.

`python -m agavus.model.named_recall <prompts.jsonl>` prints the share per baseline part;
`--retrieval` runs the named search on retrieval-v1 dev, hidden and fresh, which it was never
tuned on, and prints how many questions see a relevant article.
"""

import json
import re
import sys
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

from agavus.config.settings import load_settings
from agavus.evals.passageset import FRESH
from agavus.evals.retrievalset import DEV, HIDDEN
from agavus.model.baseline_set import TARGET, Item, chat_hits, read
from agavus.model.law_search import Hit, _folded
from agavus.model.named_search import LAW_NAME, NamedSearch, law_key, meaning_hits
from agavus.model.sft_context import LABEL

type Cited = tuple[str, str]  # (law key, article number); an empty key matches any law
ARTICLE = r"art(?:igo)?s?\.?\s*(?P<number>\d+(?:\.\d{3})*(?:-[a-z])?)"
# On folded text: "lei no 11.340, de 7 de agosto de 2006, art. 32", "codigo civil, art. 1.583".
LAW_FIRST = re.compile(
  rf"(?P<law>{LAW_NAME})(?:, de \d{{1,2}}o? de \w+ de \d{{4}}|[^,;]{{0,30}}?),\s*{ARTICLE}"
)
ARTICLE_ANY = re.compile(rf"\b{ARTICLE}")
LAW_AFTER = re.compile(rf"^[^.;]{{0,60}}?\b(?:do|da)\s+(?:{LAW_NAME})")
PARTS = ("case-exam", "dialogue", "oab-written")
UNTUNED = {"dev": DEV, "hidden": HIDDEN, "fresh": FRESH}


def article_key(written: str) -> str:
  """'1.659' and '5º' as '1659' and '5'; suffixes kept ('12-C')."""
  return written.rstrip(".").rstrip("º°o").replace(".", "").upper()


def cited(reference: str) -> set[Cited]:
  """The articles a reference cites, with the law where it names one."""
  text = _folded(" ".join(reference.split()))
  first = {(law_key(m["law"]), article_key(m["number"])) for m in LAW_FIRST.finditer(text)}
  if first:
    return first
  found: set[Cited] = set()
  matches = list(ARTICLE_ANY.finditer(text))
  for index, match in enumerate(matches):
    end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
    after = LAW_AFTER.search(text[match.end() : end])
    found.add((law_key(after.group(0)) if after else "", article_key(match["number"])))
  return found


def shown(turn: str) -> list[Cited]:
  """The (law key, article) of every excerpt label in a prompt's user turn."""
  return [
    (law_key(label["name"]), article_key(label["number"]))
    for label in LABEL.finditer(turn)
    if label["number"]
  ]


def found(needed: Iterable[Cited], labels: Sequence[Cited]) -> int:
  """How many needed articles some label shows (same number; same law where it is known)."""
  return sum(
    any(number == shown_number and law in ("", shown_law) for shown_law, shown_number in labels)
    for law, number in needed
  )


def recall(items: Iterable[Item], labels: dict[str, list[Cited]]) -> dict[str, tuple[int, int]]:
  """Per baseline part: (needed articles found, needed articles)."""
  totals = dict.fromkeys(PARTS, (0, 0))
  for item in items:
    needed = cited(item.reference)
    hit, total = totals[item.source]
    totals[item.source] = (hit + found(needed, labels.get(item.id, [])), total + len(needed))
  return totals


def labeled(hits: Iterable[Hit]) -> list[Cited]:
  """The (law key, article) of each hit, as its excerpt label shows it."""
  return [(law_key(hit.name), article_key(hit.number)) for hit in hits]


def untuned(hits: Callable[[str], Sequence[Hit]]) -> dict[str, tuple[int, int]]:
  """Per retrieval-v1 set: (questions shown a relevant article, questions that have one)."""
  totals = {}
  for name, items in UNTUNED.items():
    answerable = [item for item in items if item.relevant]
    shown_one = sum(
      found(cited("; ".join(item.relevant)), labeled(hits(item.text))) > 0 for item in answerable
    )
    totals[name] = (shown_one, len(answerable))
  return totals


def prompt_labels(path: Path) -> dict[str, list[Cited]]:
  """Each prompt's excerpt labels, by item id, from a prompts file."""
  with path.open(encoding="utf-8") as stream:
    rows = [json.loads(line) for line in stream]
  return {str(row["id"]): shown(str(row["messages"][-1]["content"])) for row in rows}


def report(totals: dict[str, tuple[int, int]]) -> str:
  """'case-exam 95% (81/85) | ...'."""
  return " | ".join(
    f"{part} {hit / max(total, 1):.0%} ({hit}/{total})" for part, (hit, total) in totals.items()
  )


def main(argv: Sequence[str] = sys.argv[1:]) -> int:
  data = load_settings().data_dir
  if list(argv) == ["--retrieval"]:
    finder = NamedSearch(data, chat_hits(data), data / "lab/named-search", meaning_hits(data))
    print(report(untuned(finder.hits)))
    return 0
  for name in argv:
    print(f"{name}: {report(recall(read(data / TARGET), prompt_labels(Path(name))))}")
  return 0


if __name__ == "__main__":
  sys.exit(main())
