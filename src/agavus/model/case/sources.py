"""Which case notes may be used, and how they become redacted chunks.

Allowlist by folder and note type: court and procedure records, case law, emails and
co-parenting documents. Strategy, analyses, petitions, transcripts, clinical and financial notes
are never read. Chunk ids are hashes, so no file name (which may hold a name) leaves here.
"""

import hashlib
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from agavus.model.case.redact import Redactor

VAULT = "obsidian-vault"
FOLDERS = ("processos", "criminal", "jurisprudencia", "magistrados", "emails", "coparentalidade")
# (folder, note type) pairs admitted; emails and co-parenting documents added by the owner on
# 2026-12-01 as sources of real family situations (raw text never becomes training text).
ADMITTED = {
  ("processos", "processo"),
  ("criminal", "processo"),
  ("jurisprudencia", "jurisprudencia"),
  ("magistrados", "jurisprudencia"),
  ("emails", "email"),
  ("coparentalidade", "documento"),
}
CHUNK = 4000  # characters; paragraphs are kept whole when they fit
_FRONT = re.compile(r"\A---\n(.*?)\n---\n?", re.S)
_TYPE = re.compile(r'^tipo:\s*"?([\w-]+)"?\s*$', re.M)
_LINK = re.compile(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]")


@dataclass(frozen=True)
class Chunk:
  """One redacted piece of a note: hashed id, note type and the text a model may see."""

  id: str
  note: str
  kind: str
  text: str


def notes(case: Path) -> Iterator[tuple[Path, str, str]]:
  """(path, type, body) of every allowlisted note, frontmatter removed and links flattened."""
  for folder in FOLDERS:
    for path in sorted((case / VAULT / folder).rglob("*.md")):
      text = path.read_text(encoding="utf-8", errors="replace")
      front = _FRONT.match(text)
      kind = _TYPE.search(front.group(1)) if front else None
      if kind and (folder, kind.group(1)) in ADMITTED and front:
        yield path, kind.group(1), _LINK.sub(r"\1", text[front.end() :])


def pieces(body: str, size: int = CHUNK) -> list[str]:
  """Split at blank lines into pieces of at most `size` characters (a longer paragraph is cut)."""
  out: list[str] = []
  current = ""
  for raw in re.split(r"\n\s*\n", body):
    paragraph = raw.strip()
    while len(paragraph) > size:
      out.append(paragraph[:size])
      paragraph = paragraph[size:]
    if current and len(current) + len(paragraph) + 2 > size:
      out.append(current)
      current = ""
    current = f"{current}\n\n{paragraph}" if current else paragraph
  if current:
    out.append(current)
  return [piece for piece in out if piece.strip()]


def chunks(case: Path, redactor: Redactor) -> tuple[list[Chunk], dict[str, int]]:
  """Redacted chunks that pass the leak gate, and counts of what was dropped and why."""
  kept: list[Chunk] = []
  dropped: dict[str, int] = {}
  for path, kind, body in notes(case):
    relative = path.relative_to(case).as_posix()
    note = hashlib.sha256(relative.encode()).hexdigest()[:16]
    for index, piece in enumerate(pieces(body)):
      text = redactor.redact(piece)
      leaks = redactor.leaks(text)
      for leak in leaks:
        dropped[leak] = dropped.get(leak, 0) + 1
      if not leaks:
        digest = hashlib.sha256(f"{relative}#{index}".encode()).hexdigest()[:16]
        kept.append(Chunk(id=digest, note=note, kind=kind, text=text))
  return kept, dropped
