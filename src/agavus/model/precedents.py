"""STF and STJ precedents in the research index, and the lookup the chat's excerpts can use.

`agavus.corpus.jurisprudence` writes the family-law and domestic-violence precedents of the
Advocacia Aberta base to `<data_dir>/lab/jurisprudence/precedents.jsonl` (súmulas, STJ theses,
repetitive and general-repercussion themes, Informativo entries, decision summaries). This
module embeds them as `precedent` passages with the local encoder (nothing leaves the Mac),
each cited by its official URL and credited to the court and to the repository commit, and
finds the closest ones for a question. A precedent only joins the excerpts when it is close
(`MAX_DISTANCE`); it is labeled by its name ('STJ, Súmula 536'), never as an article.
"""

import json
import re
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import cast

from lancedb.table import Table

from agavus.config.settings import load_settings
from agavus.corpus.anonymize import contains_personal_data
from agavus.corpus.jurisprudence import TARGET
from agavus.model.law_search import Hit
from agavus.model.sft_context import WHOLE
from agavus.retrieve import research
from agavus.retrieve.encoder import IndexEncoder
from agavus.status.jobs import Job, Meter

KIND = "precedent"
SOURCE_LABEL = "fonte:advocacia-aberta"
NAMES = {
  "sumula": "Súmula",
  "sumula_vinculante": "Súmula Vinculante",
  "tese": "Jurisprudência em Teses",
  "tema_repetitivo": "Tema Repetitivo",
  "tema_rg": "Tema de Repercussão Geral",
  "informativo": "Informativo",
  "acordao": "acórdão",
}
LIMIT = 2  # precedents shown beside the law articles
# Normalized E5 distance. On 32 question-precedent pairs Jev found the helpful ones below ~0.65
# and nearly none past 0.75 (an unrelated question sat at 1.29), 2026-12-03.
MAX_DISTANCE = 0.65
SAME = 120  # characters compared to drop one statement repeated in several thesis editions
SEPARATOR = " — "


def name(row: dict[str, object]) -> str:
  """How Agathe cites a precedent: 'STJ, Súmula 536', 'STJ, Jurisprudência em Teses 77/15'."""
  return f"{row['court']}, {NAMES.get(str(row['kind']), str(row['kind']))} {row['number']}"


def passages(data: Path) -> tuple[list[research.Passage], int]:
  """Every precedent as a citable passage, and how many failed the personal-data scan."""
  found, skipped = [], 0
  for line in (data / TARGET).read_text(encoding="utf-8").splitlines():
    row = cast(dict[str, object], json.loads(line))
    text = str(row["text"])
    if contains_personal_data(text):
      skipped += 1
      continue
    credit = f"{name(row)}{SEPARATOR}{row['title']} (via {row['source']})"
    origin = f"{row['origin_ref']}#{row['id']}"  # one URL can hold several precedents
    labels = (SOURCE_LABEL, f"tipo:{row['kind']}", f"tribunal:{str(row['court']).lower()}")
    found.append(research.Passage(KIND, origin, text, credit, labels))
  return found, skipped


def nearest(table: Table, encoder: IndexEncoder, question: str, limit: int = LIMIT) -> list[Hit]:
  """The closest precedents within `MAX_DISTANCE`, as excerpts labeled by their name."""
  if not question.strip():
    return []
  vector = encoder.encode_queries([question])[0].astype("<f4").tolist()
  where = f"kind = {research.quoted(KIND)}"
  rows = table.search(vector).where(where, prefilter=True).limit(limit * 3).to_list()
  hits: dict[str, Hit] = {}
  for row in rows:
    if float(cast(float, row["_distance"])) > MAX_DISTANCE:
      break
    root = str(row["origin"]).split(research.FRAGMENT)[0]
    label = str(row["credit"]).split(SEPARATOR)[0]
    same = re.sub(r"\W+", " ", str(row["text"]).lower())[:SAME]
    if root not in hits and same not in {
      re.sub(r"\W+", " ", h.text.lower())[:SAME] for h in hits.values()
    }:
      hits[root] = Hit(root.split("#")[0], label, WHOLE, str(row["text"]))
  return list(hits.values())[:limit]


def lookup(data: Path) -> Callable[[str], list[Hit]]:
  """The close precedents for a question, from the research index; none without the encoder."""
  encoder = research.index_encoder(data)
  if encoder is None:
    return lambda _: []
  table = research.encoder_table(data, encoder)
  return lambda question: nearest(table, encoder, question[:2000])


def index(data: Path) -> int:
  """Embed every precedent into the research index, showing progress on the dashboard."""
  found, skipped = passages(data)
  job = Job(
    "embed-precedents",
    "Embed STF/STJ precedents",
    "Turns the family-law and Maria da Penha súmulas, theses and themes into vectors so the "
    "chat can show them beside the law articles.",
    "mac",
    "precedents",
    0,
    len(found),
  )
  meter = Meter(data, job)
  meter.update(0, detail=f"{skipped} left out by the personal-data scan")
  count = research.index_all(data, found, KIND, meter.update)
  meter.update(count, state="complete", detail=f"Embedded; {skipped} left out (personal data)")
  return count


def main(argv: Sequence[str] | None = None) -> int:
  """`python -m agavus.model.precedents [question]`: index, or look a question up."""
  data = load_settings().data_dir
  args = list(sys.argv[1:] if argv is None else argv)
  if not args:
    print(f"{index(data)} precedents indexed")
    return 0
  encoder = research.index_encoder(data)
  if encoder is None:
    print("Local multilingual encoder unavailable", file=sys.stderr)
    return 1
  for hit in nearest(research.encoder_table(data, encoder), encoder, " ".join(args), 5):
    print(f"{hit.name}\n  {hit.text[:300]}\n  {hit.origin_ref}")
  return 0


if __name__ == "__main__":
  sys.exit(main())
