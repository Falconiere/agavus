"""OAB bar-exam questions (multiple choice, A-D, official answer key) for Agathe's training.

`python -m agavus.model.oab_cli fetch` downloads public Hugging Face datasets through the
datasets-server rows API into `<data_dir>/lab/text/oab/<name>.jsonl` (raw, never edited);
`questions` normalizes them. Licenses are recorded in docs/llm-lab.md §3: the exams carry no
license, so they stay local and no model trained on them is published. The newest exams are
held out for evaluation (`held_out`).
"""

import ast
import json
import re
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import httpx
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from agavus.corpus.anonymize import anonymize, contains_personal_data
from agavus.retrieve import research

ROWS = "https://datasets-server.huggingface.co/rows"
PAGE = 100
SOURCES = {"oab_exams": "eduagarcia/oab_exams"}
FOLDER = Path("lab/text/oab")
LETTERS = ("A", "B", "C", "D")
HELD_OUT_FROM = 2025  # exams from this year on are evaluation only, never training


@dataclass(frozen=True)
class Question:
  """One official question: exam, area, statement, options A-D and the official answer."""

  id: str
  exam: str
  year: int
  area: str
  statement: str
  options: tuple[str, ...]
  answer: str
  nullified: bool

  def prompt(self) -> str:
    """The question as a user would paste it."""
    lines = [self.statement.strip(), ""]
    lines += [
      f"({letter}) {text.strip()}" for letter, text in zip(LETTERS, self.options, strict=True)
    ]
    return "\n".join(lines)


def fetch(dataset: str, target: Path, client: httpx.Client) -> int:
  """Download every row once (an existing complete file is kept); returns the row count."""
  if target.is_file():
    return sum(1 for _ in target.open(encoding="utf-8"))
  rows: list[str] = []
  offset, total = 0, None
  while total is None or offset < total:
    params: dict[str, str | int] = {
      "dataset": dataset,
      "config": "default",
      "split": "train",
      "offset": offset,
      "length": PAGE,
    }
    response = client.get(ROWS, params=params, timeout=60)
    response.raise_for_status()
    page = response.json()
    total = int(page["num_rows_total"])
    rows += [json.dumps(item["row"], ensure_ascii=False) for item in page["rows"]]
    offset += PAGE
    time.sleep(0.5)
  target.parent.mkdir(parents=True, exist_ok=True)
  part = target.with_suffix(".part")
  part.write_text("\n".join(rows) + "\n", encoding="utf-8")
  part.replace(target)
  return len(rows)


def _choices(value: object) -> tuple[str, ...]:
  """The rows API may hand `choices` as a dict or as its Python repr."""
  data = ast.literal_eval(value) if isinstance(value, str) else value
  texts = data.get("text", []) if isinstance(data, dict) else []
  return tuple(str(text) for text in texts)


def questions(path: Path) -> Iterator[Question]:
  """Normalized questions with exactly four options and a valid answer letter."""
  for line in path.open(encoding="utf-8"):
    row = json.loads(line)
    options = _choices(row.get("choices"))
    answer = str(row.get("answerKey", "")).strip().upper()
    if len(options) != len(LETTERS) or answer not in LETTERS:
      continue
    yield Question(
      id=str(row["id"]),
      exam=str(row.get("exam_id", "")),
      year=int(str(row.get("exam_year", "0")) or 0),
      area=str(row.get("question_type", "")),
      statement=str(row.get("question", "")),
      options=options,
      answer=answer,
      nullified=str(row.get("nullified", "")).lower() == "true",
    )


def trainable(question: Question) -> bool:
  """Valid, not annulled and older than the held-out exams."""
  return not question.nullified and question.year < HELD_OUT_FROM and bool(question.statement)


ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50}
_ROMAN_EXAM = re.compile(
  r"\b(X{0,4}(?:IX|IV|V?I{0,3})|XL(?:IX|IV|V?I{0,3})|L)_?\s*(?:EXAME|_EXAME)", re.I
)
_OAB_ROMAN = re.compile(r"OAB\s*([XLVI]{2,})(?![A-Z])", re.I)
_NUMBERED = re.compile(r"OAB\s*0?(\d{2})(?!\d)", re.I)
EXAMS = range(10, 61)  # plausible exam ordinals written as digits
YEARS = range(19, 41)  # plausible two-digit years in 'oabYYn' codes
_YEARLY = re.compile(r"oab\s*(\d{2})(\d)(?!\d)", re.I)
FIRST_HELD_OUT_EXAM = 43  # the 43rd exam (first of 2025) onwards is evaluation only
CREDIT = "OAB/FGV, Exame de Ordem Unificado (prova oficial); sem licença declarada; uso local"


def roman(text: str) -> int:
  """Value of a Roman numeral made of I, V, X, L (exam numbers go up to XLVII)."""
  values = [ROMAN[char] for char in text.upper()]
  return sum(-v if i + 1 < len(values) and v < values[i + 1] else v for i, v in enumerate(values))


def exam_number(name: str) -> int | None:
  """The exam's ordinal from a FGV file name: 'XXXVIII', 'OAB43', 'OAB 47'; None if unknown.

  Names such as 'oab242' encode year and sitting (2024, 2nd) instead of the ordinal.
  """
  plain = name.replace("%20", " ").replace("_", " ")
  for pattern in (_ROMAN_EXAM, _OAB_ROMAN):
    match = pattern.search(plain)
    if match and match.group(1):
      return roman(match.group(1))
  numbered = _NUMBERED.search(plain)
  if numbered and int(numbered.group(1)) in EXAMS:
    return int(numbered.group(1))
  return None


def exam_year(name: str) -> int | None:
  """Year from FGV's 'oabYYn' codes (e.g. oab242 -> 2024), when no ordinal is present."""
  match = _YEARLY.search(name)
  return 2000 + int(match.group(1)) if match and int(match.group(1)) in YEARS else None


def held_out(name: str, first_page: str = "") -> bool:
  """Evaluation-only material: the 43rd exam or later, or a 2025+ year code. The file name is
  checked first, then the PDF's first page (FGV prints 'XXXVIII EXAME DE ORDEM UNIFICADO')."""
  number = exam_number(name) or exam_number(first_page)
  year = exam_year(name)
  return (number is not None and number >= FIRST_HELD_OUT_EXAM) or (
    year is not None and year >= HELD_OUT_FROM
  )


def pdf_pages(path: Path) -> list[str]:
  """Text of each page; pages without a text layer come back empty."""
  reader = PdfReader(str(path))
  return [(page.extract_text() or "").strip() for page in reader.pages]


def extract(folder: Path, target: Path) -> tuple[int, int]:
  """Every manifest PDF -> one JSONL row per page with its held-out flag; (kept, held out)."""
  rows: list[str] = []
  kept = held = 0
  for line in (folder / "manifest.jsonl").open(encoding="utf-8"):
    entry = json.loads(line)
    try:
      pages = pdf_pages(folder / entry["file"])
    except (OSError, ValueError, PdfReadError):
      continue
    evaluation = held_out(entry["file"], pages[0][:3000] if pages else "")
    held += evaluation
    kept += not evaluation
    for number, text in enumerate(pages, 1):
      if text:
        row = {"file": entry["file"], "page": number, "held_out": evaluation, "text": text}
        rows.append(json.dumps(row, ensure_ascii=False))
  target.write_text("\n".join(rows) + "\n", encoding="utf-8")
  return kept, held


def clean_page(text: str) -> str:
  """The page unchanged when it is clean; otherwise with contact details (emails, phones, tax
  ids) blanked; '' when personal data still remains. Clean pages stay byte-identical, so pages
  already in the index never conflict with a rerun."""
  if not text.strip() or not contains_personal_data(text):
    return text.strip() and text
  cleaned = anonymize(text)
  return "" if contains_personal_data(cleaned) else cleaned


def passages(pages: Path, exams: Path) -> Iterator[research.Passage]:
  """Index passages: training-side FGV pages and older dataset questions with their key."""
  for line in pages.open(encoding="utf-8"):
    row = json.loads(line)
    text = clean_page(row["text"])
    if not row["held_out"] and text:
      origin = f"fgv:{row['file']}#p{row['page']}"
      yield research.Passage(kind="oab", origin=origin, text=text, credit=CREDIT)
  for question in questions(exams):
    if trainable(question):
      answer = question.options[LETTERS.index(question.answer)]
      text = f"{question.prompt()}\n\nGabarito oficial: ({question.answer}) {answer}"
      yield research.Passage(
        kind="oab", origin=f"oab_exams:{question.id}", text=text, credit=CREDIT
      )


def fgv_labels(name: str, first_page: str = "") -> list[str]:
  """Subject labels for one FGV file: source, document type and exam number when known."""
  lower = name.lower().replace("%20", " ")
  kind = (
    "tipo:padrao-de-resposta"
    if "padr" in lower or "justificado" in lower
    else "tipo:gabarito"
    if "gabarito" in lower
    else "tipo:caderno"
    if "caderno" in lower or "tipo" in lower
    else "tipo:outro"
  )
  number = exam_number(name) or exam_number(first_page)
  return ["fonte:fgv", kind, *([f"exame:{number}"] if number else [])]


def labels(pages: Path, exams: Path) -> dict[str, list[str]]:
  """{document: labels} for everything `passages` indexes (documents are origins without #)."""
  found: dict[str, list[str]] = {}
  for line in pages.open(encoding="utf-8"):
    row = json.loads(line)
    if not row["held_out"] and f"fgv:{row['file']}" not in found:
      first = row["text"][:3000] if row["page"] == 1 else ""
      found[f"fgv:{row['file']}"] = fgv_labels(row["file"], first)
  for question in questions(exams):
    if trainable(question):
      found[f"oab_exams:{question.id}"] = ["fonte:oab-exams", f"area:{question.area.lower()}"]
  return found
