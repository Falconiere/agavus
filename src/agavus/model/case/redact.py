"""Replace names, identifiers and addresses in case text, then refuse anything that still leaks.

Names come from the private role map (`roles.py`); everything else is pattern based. `leaks`
is the fail-closed gate: a chunk with any remaining name part or identifier is dropped, never
sent to a model or into training.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

from agavus.corpus.anonymize import anonymize, contains_personal_data
from agavus.model.case.roles import fold, name_words

# Generic identifiers, applied after names. Each is (pattern, replacement).
_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
  (re.compile(r"https?://\S+|www\.\S+"), "[LINK]"),  # links carry ids and mailbox paths
  (re.compile(r"\b\d{7}-?\d{2}\.?\d{4}\.?\d\.?\d{2}\.?\d{4}\b"), "[PROCESSO]"),
  (re.compile(r"(?i)\bOAB\s*/?\s*[A-Z]{2}\s*(?:n[ºo°.]?\s*)?\d[\d.]*\b"), "[OAB]"),
  (
    re.compile(r"(?i)\b(?:RG|CNH|identidade|passaporte)\s*(?:n[ºo°.]?\s*)?:?\s*[\d.\-/xX]{5,20}"),
    "[DOCUMENTO]",
  ),
  (re.compile(r"\b\d{2}\.\d{3}\.\d{3}/\d{4}-\d{2}\b"), "[CNPJ]"),
  (re.compile(r"\b\d{3}\.[\d*]{3}\.[\d*]{3}-\d{2}\b"), "[CPF]"),  # partly masked CPFs
  (re.compile(r"(?i)\b(?:ag[êe]ncia|conta(?:\s+corrente)?|pix)\s*:?\s*[\d.\-/]{3,}"), "[CONTA]"),
  (re.compile(r"\b[A-Z]{3}-?\d[A-Z0-9]\d{2}\b"), "[PLACA]"),
  (
    re.compile(
      r"\b(?:SQN|SQS|SQSW|SQNW|SHIS|SHIN|SHCES|SMDB|SMPW|SHTN|QI|QL|QE|QS|QR|QNM|QNN|CLN|CLS|"
      r"CRN|CRS|SCLN|SCLS|SGAN|SGAS|SEPN|SEPS|SHN|SHS|SCN|SCS|SIG|SIA)\s*\d+[^\n;]{0,60}"
    ),
    "[ENDEREÇO]",
  ),
  (
    re.compile(
      r"\b(?:Rua|Av\.|Avenida|Alameda|Travessa|Rodovia|Estrada|Quadra|Conjunto|Lote|Bloco|"
      r"Apto\.?|Apartamento|Condom[ií]nio)\s+[^\n;,]{1,60}"
    ),
    "[ENDEREÇO]",
  ),
  (
    re.compile(
      r"\b(?:[A-ZÀ-Ú][\wÀ-ú]+\s+){1,4}(?:Advogados(?:\s+Associados)?|Advocacia|"
      r"Sociedade\s+de\s+Advogados)\b"
    ),
    "[ESCRITÓRIO]",
  ),
  (re.compile(r"\b\d{8,}\b"), "[NÚMERO]"),
  (
    re.compile(r"(?:\+?55[\s.-]?)?(?:\(?\d{2}\)?[\s.-]?)?(?:9\s?)?\d{4}[\s.-]\d{4}\b"),
    "[TELEFONE]",
  ),
)
_RESIDUE = (
  re.compile(r"\b\d{7}-?\d{2}\.?\d{4}\.?\d\.?\d{2}\.?\d{4}\b"),
  re.compile(r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b"),
  re.compile(r"\b\d{8,}\b"),
)
# Capitalized words that also appear in detected names but are institutions or places in court
# text; they are never matched alone (the full detected name is still replaced).
COMMON = frozenset(
  {
    "brasil",
    "brasilia",
    "federal",
    "distrito",
    "territorios",
    "tribunal",
    "justica",
    "juizado",
    "vara",
    "ministerio",
    "publico",
    "estado",
    "republica",
    "policia",
    "civil",
    "militar",
    "delegacia",
    "defensoria",
    "banco",
    "caixa",
    "economica",
    "nacional",
    "superior",
    "regional",
    "familia",
    "criminal",
    "violencia",
    "domestica",
    "secretaria",
    "conselho",
    "tutelar",
    "direito",
    "turma",
    "camara",
    "maria",
    "penha",
    "santa",
    "sao",
  }
)
_KEEP = re.compile(r"(?i)\bMaria\s+da\s+Penha\b")  # the law's name contains a first name


@dataclass(frozen=True)
class Redactor:
  """Names (longest first) -> placeholders, plus the folded name parts the gate checks."""

  names: tuple[tuple[re.Pattern[str], str], ...]
  parts: frozenset[str]

  def redact(self, text: str) -> str:
    kept: list[str] = []

    def hold(match: re.Match[str]) -> str:
      kept.append(match.group(0))
      return f"\x00{len(kept) - 1}\x00"

    text = _KEEP.sub(hold, text)
    for pattern, label in self.names:
      text = pattern.sub(label, text)
    for pattern, label in _PATTERNS:
      text = pattern.sub(label, text)
    text = anonymize(text)
    return re.sub(r"\x00(\d+)\x00", lambda match: kept[int(match.group(1))], text)

  def leaks(self, text: str) -> list[str]:
    """What kinds of personal data remain (never the values themselves)."""
    found: list[str] = []
    plain = _KEEP.sub("", text)
    words = {fold(word) for word in re.findall(r"[\wÀ-ÿ'-]+", plain) if word[:1].isupper()}
    if words & self.parts:
      found.append("name")
    if contains_personal_data(text):
      found.append("contact or tax id")
    if any(pattern.search(text) for pattern in _RESIDUE):
      found.append("long number")
    return found


def _letter(char: str, *, first: bool) -> str:
  """One folded letter as a class: any accent; a name's first letter only in upper case."""
  variants = char.upper() + _ACCENTS.get(char, "")
  variants = "".join(item for item in variants if item.isupper()) if first else char + variants
  return f"[{variants}]"


def _pattern(name: str) -> re.Pattern[str]:
  """Whole word, accents optional ('Lucia' matches 'Lúcia'), each word capitalized: names are
  proper nouns, so the ordinary word 'leite' is left alone while the surname 'Leite' is not."""
  words = []
  for word in fold(name).split():
    letters = (
      _letter(char, first=index == 0) if char.isalpha() else re.escape(char)
      for index, char in enumerate(word)
    )
    words.append("".join(letters))
  return re.compile(r"(?<![\wÀ-ÿ])" + r"\s+".join(words) + r"(?![\wÀ-ÿ])")


_ACCENTS = {
  "a": "áàâãäÁÀÂÃÄ",
  "e": "éèêëÉÈÊË",
  "i": "íìîïÍÌÎÏ",
  "o": "óòôõöÓÒÔÕÖ",
  "u": "úùûüÚÙÛÜ",
  "c": "çÇ",
  "n": "ñÑ",
}


def redactor(mapping: dict[str, str]) -> Redactor:
  """Build from a {name: placeholder} map; longer names are replaced before their parts."""
  ordered = sorted(mapping.items(), key=lambda item: -len(item[0]))
  parts = frozenset(
    fold(word) for name in mapping for word in name_words(name) if fold(word) not in COMMON
  )
  return Redactor(names=tuple((_pattern(name), label) for name, label in ordered), parts=parts)


def load(path: Path) -> Redactor:
  """The private map: generated roles, locally detected names, then the owner's `extra` edits."""
  document = json.loads(path.read_text(encoding="utf-8"))
  sections = ("generated", "detected", "extra")  # later sections win
  mapping = {
    name: label for section in sections for name, label in document.get(section, {}).items()
  }
  for name, label in document.get("detected", {}).items():  # a surname alone is still a name
    for word in name_words(name):
      if fold(word) not in COMMON:
        mapping.setdefault(word, label)
  return redactor({str(name): str(label) for name, label in mapping.items()})
