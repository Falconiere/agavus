"""Binding and persuasive case law for Agathe's areas, from the Advocacia Aberta base.

The MIT-licensed repository emidio-trancoso/advocacia-aberta keeps the STF and STJ súmulas, the
STJ's Jurisprudência em Teses, the STJ repetitive themes, the STF general-repercussion themes,
STF Informativo entries and STJ decision summaries as JSON, each record with its official URL
(owner's request, 2026-12-03). This module reads a local clone (data only; none of its code
runs) and keeps what concerns family law or domestic violence: records whose own subject fields
or text match `SUBJECT`. Cancelled súmulas are left out. Every precedent keeps its official URL
as `origin_ref`, so an answer can cite it verbatim, and names the repository commit it came from.
"""

import json
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

from agavus.config.settings import load_settings

CLONE = Path("external/advocacia-aberta/src")
DATA = Path("ferramentas/pesquisa/vade-mecum/data")
TARGET = Path("lab/jurisprudence/precedents.jsonl")
LICENSE = "MIT"
# Family law and domestic violence, the two areas Agathe answers (AGENTS.md scope). `CORE` names
# a subject outright; `SUBJECT` adds words that are family law only in context ('adoção do
# rito', a spouse in a tax case), so long decision summaries must show `CORE` in their head.
CORE = re.compile(
  r"maria da penha|11\.340|viol[eê]ncia dom[eé]stica|viol[eê]ncia (?:contra a )?mulher|"
  r"medidas? protetivas?|feminic[ií]dio|perspectiva de g[eê]nero|pens[aã]o aliment|"
  r"a[cç][aã]o de alimentos|obriga[cç][aã]o aliment|presta[cç][aã]o aliment|alimentand|"
  r"alimentante|guarda (?:compartilhada|unilateral|d[aoe]s? (?:filh|menor|crian))|"
  r"aliena[cç][aã]o parental|div[oó]rcio|uni[aã]o est[aá]vel|regime de bens|"
  r"conviv[eê]ncia familiar|direito de visita|poder familiar|investiga[cç][aã]o de paternidade|"
  r"direito de fam[ií]lia",
  re.IGNORECASE,
)
SUBJECT = re.compile(
  CORE.pattern + r"|alimentos|partilha|filia[cç][aã]o|paternidade|casamento|c[oô]njuge|"
  r"companheir[oa]|ado[cç][aã]o de (?:crian|menor|adolescente)",
  re.IGNORECASE,
)
HEAD = 300  # characters of a long summary that state its subject
LONG = ("acordao", "informativo")
type Row = dict[str, object]


@dataclass(frozen=True)
class Precedent:
  """One precedent as Agathe may show it: what it says and where it is published."""

  id: str  # e.g. 'stj-sumula-536', 'stj-tese-JT_123_T04'
  kind: str  # sumula, sumula_vinculante, tese, tema_repetitivo, tema_rg, informativo, acordao
  court: str  # STJ or STF
  number: str
  title: str  # the edition, theme or subject the court gave it
  text: str  # the statement, thesis or summary, verbatim from the source
  date: str
  origin_ref: str  # the official URL
  source: str  # repository and commit


def _text(value: object) -> str:
  return " ".join(str(value or "").split())


def _link(row: Row) -> str:
  """The record's own URL, else the official page its `links` give, theme page first."""
  links = row.get("links")
  if isinstance(links, dict):
    for key in ("paginaTema", "edicao", "consultaProcessual", *links):
      if isinstance(links.get(key), str):
        return _text(links[key])
  return _text(row.get("url"))


def _records(path: Path, key: str) -> list[Row]:
  found = json.loads(path.read_text(encoding="utf-8")).get(key) or {}
  values = found.values() if isinstance(found, dict) else found
  return [cast(Row, row) for row in values if isinstance(row, dict)]


def _sumulas(data: Path, court: str, name: str, kind: str) -> Iterator[Precedent]:
  for row in _records(data / name, "sumulas"):
    if _text(row.get("status")).lower() in ("ativa", "vigente", ""):
      text = _text(row.get("enunciado"))
      title = _text(row.get("tema") or row.get("area") or row.get("ramo"))
      yield Precedent(
        f"{court.lower()}-{kind}-{row.get('numero')}",
        kind,
        court,
        _text(row.get("numero")),
        title,
        text,
        _text(row.get("data")),
        _link(row),
        "",
      )


def _theses(data: Path) -> Iterator[Precedent]:
  for row in _records(data / "jt_stj.json", "teses"):
    yield Precedent(
      f"stj-tese-{row.get('id')}",
      "tese",
      "STJ",
      f"{row.get('edicao')}/{row.get('tese_numero')}",
      _text(row.get("edicao_titulo")),
      _text(row.get("enunciado")),
      _text(row.get("data_publicacao")),
      _link(row),
      "",
    )


def _themes(data: Path) -> Iterator[Precedent]:
  for row in _records(data / "flash_temas_stj.json", "temas"):
    thesis = _text(row.get("teseFirmada"))
    if thesis:
      title = _text(" · ".join(map(str, cast(list[object], row.get("assuntos") or []))))
      yield Precedent(
        f"stj-tema-{row.get('numero')}",
        "tema_repetitivo",
        "STJ",
        _text(row.get("numero")),
        title or _text(row.get("ramo")),
        thesis,
        _text(row.get("dataJulgamento")),
        _link(row),
        "",
      )
  for row in _records(data / "temas_rg_stf.json", "temas"):
    thesis = _text(row.get("tese"))
    if thesis:
      yield Precedent(
        f"stf-tema-{row.get('numero')}",
        "tema_rg",
        "STF",
        _text(row.get("numero")),
        _text(row.get("titulo")),
        thesis,
        _text(row.get("dataTese")),
        _link(row),
        "",
      )


def _summaries(data: Path) -> Iterator[Precedent]:
  for row in _records(data / "informativo_stf.json", "informativos"):
    text = _text(row.get("teseJulgado") or row.get("resumo"))
    yield Precedent(
      f"stf-inf-{row.get('id')}",
      "informativo",
      "STF",
      _text(row.get("edicao")),
      _text(row.get("titulo")),
      text,
      _text(row.get("dataJulgamento")),
      _link(row),
      "",
    )
  for row in _records(data / "espelhos_stj.json", "espelhos"):
    text = _text(row.get("teseJuridica") or row.get("ementa"))
    number = f"{_text(row.get('classe'))} {_text(row.get('numeroProcesso'))}"
    title = _text(row.get("tema") or row.get("orgao"))
    yield Precedent(
      f"stj-acordao-{row.get('id')}",
      "acordao",
      "STJ",
      number,
      title,
      text,
      _text(row.get("dataPublicacao")),
      _link(row),
      "",
    )


SOURCES: tuple[Callable[[Path], Iterator[Precedent]], ...] = (
  lambda data: _sumulas(data, "STJ", "sumulas_stj.json", "sumula"),
  lambda data: _sumulas(data, "STF", "sumulas_stf.json", "sumula"),
  lambda data: _sumulas(data, "STF", "sumulas_vinculantes.json", "sumula_vinculante"),
  _theses,
  _themes,
  _summaries,
)


def _relevant(item: Precedent) -> bool:
  if item.kind in LONG:
    return bool(CORE.search(f"{item.title} {item.text[:HEAD]}"))
  return bool(SUBJECT.search(f"{item.title} {item.text}"))


def precedents(clone: Path, commit: str) -> list[Precedent]:
  """Family-law and domestic-violence precedents with text and an official URL, deduplicated."""
  data, kept, seen = clone / DATA, [], set()
  source = f"emidio-trancoso/advocacia-aberta@{commit[:12]} ({LICENSE})"
  for read in SOURCES:
    for item in read(data):
      if item.id in seen or not item.text or not item.origin_ref.startswith("http"):
        continue
      if _relevant(item):
        seen.add(item.id)
        kept.append(Precedent(**{**asdict(item), "source": source}))
  return kept


def main() -> int:
  """Write `<data_dir>/lab/jurisprudence/precedents.jsonl` from the local clone."""
  data_dir = load_settings().data_dir
  clone = data_dir / CLONE
  commit = subprocess.run(
    ["git", "-C", str(clone), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
  ).stdout.strip()
  found = precedents(clone, commit)
  target = data_dir / TARGET
  target.parent.mkdir(parents=True, exist_ok=True)
  lines = (json.dumps(asdict(item), ensure_ascii=False) for item in found)
  target.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
  for (court, kind), count in sorted(Counter((p.court, p.kind) for p in found).items()):
    print(f"{court} {kind:18} {count}")
  print(f"{len(found)} precedents -> {target}")
  return 0


if __name__ == "__main__":
  sys.exit(main())
