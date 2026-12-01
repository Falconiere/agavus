"""Map every person in the case notes to a role placeholder such as [GENITOR] or [JUÍZA].

Names never live in this repository: they are read from the private notes at runtime and the
resulting map is written only under the gitignored data directory, where the owner reviews it.
"""

import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

PEOPLE = ("pessoas", "magistrados")  # folders of person notes inside the case vault
MIN_PART = 3  # name parts shorter than this (initials, "de") are never matched alone
_FRONT = re.compile(r"\A---\n(.*?)\n---", re.S)
_FIELD = re.compile(r'^(\w+):\s*"?(.*?)"?\s*$')
_SKIP = {"da", "de", "do", "das", "dos", "e", "dr", "dra"}
# (substring in the folded role text, placeholder); the first match wins, so order matters.
_RULES: tuple[tuple[str, str], ...] = (
  ("filha", "[CRIANÇA]"),
  ("filho", "[CRIANÇA]"),
  ("avo paterna", "[AVÓ PATERNA]"),
  ("avo materna", "[AVÓ MATERNA]"),
  ("avo paterno", "[AVÔ PATERNO]"),
  ("avo materno", "[AVÔ MATERNO]"),
  ("ex-esposa", "[GENITORA]"),
  ("ex-companheira", "[GENITORA]"),
  ("ex-esposo", "[GENITOR]"),
  ("ex-marido", "[GENITOR]"),
  ("ex-companheiro", "[GENITOR]"),
  ("mae de", "[GENITORA]"),
  ("pai de", "[GENITOR]"),
  ("psiquiatra", "[PSIQUIATRA]"),
  ("psicolog", "[PSICÓLOGA]"),
  ("baba", "[BABÁ]"),
  ("irma de", "[TIA]"),
  ("irmao de", "[TIO]"),
  ("desembarg", "[DESEMBARGADOR]"),
  ("promotor", "[PROMOTOR]"),
  ("delegad", "[DELEGADO]"),
  ("juiza", "[JUÍZA]"),
  ("juiz", "[JUIZ]"),
  ("testemunha", "[TESTEMUNHA]"),
  ("vizinh", "[TESTEMUNHA]"),
  ("domestica", "[TESTEMUNHA]"),
  ("cuidadora", "[TESTEMUNHA]"),
)


def fold(text: str) -> str:
  """Lower case without accents, for matching only."""
  plain = unicodedata.normalize("NFKD", text)
  return "".join(char for char in plain if not unicodedata.combining(char)).casefold()


@dataclass(frozen=True)
class Person:
  """One person note: its full names (file stem and title) and folded role text."""

  names: tuple[str, ...]
  role: str
  judge: bool


def _person(path: Path, judge: bool) -> Person:
  text = path.read_text(encoding="utf-8", errors="replace")
  fields: dict[str, str] = {}
  front = _FRONT.match(text)
  for line in front.group(1).splitlines() if front else ():
    match = _FIELD.match(line)
    if match:
      fields[match.group(1)] = match.group(2)
  slug = re.sub(r"[-_]+", " ", path.stem)  # note files are slugs: "first-last" -> "first last"
  names = tuple(dict.fromkeys(name for name in (fields.get("title", ""), slug) if name.strip()))
  role = fold(" ".join((fields.get("papel", ""), fields.get("relacao", ""))))
  return Person(names=names, role=role, judge=judge)


def people(vault: Path) -> list[Person]:
  """Every person note in the case vault, judges flagged by their folder."""
  return [
    _person(path, folder == "magistrados")
    for folder in PEOPLE
    for path in sorted((vault / folder).glob("*.md"))
  ]


def _lawyer(role: str, parents: dict[str, str]) -> str:
  """Whose lawyer, judged by which parent's first name the role text mentions."""
  noun = "ADVOGADA" if "advogada" in role else "ADVOGADO"
  for first, placeholder in parents.items():
    if re.search(rf"\b{re.escape(first)}\b", role):
      side = "DO GENITOR" if placeholder == "[GENITOR]" else "DA GENITORA"
      return f"[{noun} {side}]"
  return f"[{noun}]"


def placeholder(person: Person, parents: dict[str, str]) -> str:
  """The role placeholder for one person; unknown roles become a generic [PESSOA]."""
  if "advogad" in person.role:
    return _lawyer(person.role, parents)
  found = next((label for key, label in _RULES if key in person.role), None)
  return found or ("[MAGISTRADO]" if person.judge else "[PESSOA]")


def name_words(name: str) -> list[str]:
  """The parts of a name worth matching alone: no connectors, titles or 1-2 letter words."""
  return [
    word
    for word in re.findall(r"[\wÀ-ÿ']+", name)
    if len(word) >= MIN_PART and fold(word) not in _SKIP
  ]


def role_map(found: list[Person]) -> dict[str, str]:
  """Full names and single name parts -> placeholder; a part shared by several roles -> [NOME]."""
  first = {p.names[0]: placeholder(p, {}) for p in found if p.names}
  parents = {
    fold(name_words(name)[0]): label
    for name, label in first.items()
    if label in {"[GENITOR]", "[GENITORA]"} and name_words(name)
  }
  mapping: dict[str, str] = {}
  parts: dict[str, set[str]] = {}
  for person in found:
    label = placeholder(person, parents)
    for name in person.names:
      mapping[name] = label
      for word in name_words(name):
        parts.setdefault(word, set()).add(label)
  for word, labels in parts.items():
    mapping.setdefault(word, labels.pop() if len(labels) == 1 else "[NOME]")
  return mapping


def write_map(vault: Path, target: Path) -> Counter[str]:
  """Write (or refresh) the private map; `detected` names and owner `extra` edits survive."""
  previous = json.loads(target.read_text(encoding="utf-8")) if target.is_file() else {}
  kept = previous if isinstance(previous, dict) else {}
  mapping = role_map(people(vault))
  target.parent.mkdir(parents=True, exist_ok=True)
  document = {
    "generated": mapping,
    "detected": kept.get("detected", {}),
    "extra": kept.get("extra", {}),
  }
  target.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")
  return Counter(mapping.values())
