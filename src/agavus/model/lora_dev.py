"""Build a small, provenance-preserving local review set with live public retrieval."""

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path

from agavus.config.settings import load_settings
from agavus.corpus.storage import CorpusStorage
from agavus.model.bundle import digest
from agavus.model.chat_search import ChatSearch
from agavus.model.law_search import Hit
from agavus.model.sft import SFT_DIR, Conversation, conversation_bytes, load_conversations
from agavus.model.sft_context import question_of, with_context
from agavus.retrieve.encoder import load_encoder
from agavus.taxonomy.areas import FAMILIA, MARIA_DA_PENHA

INPUT = SFT_DIR.parent / "dialogues" / "sft" / "dev.jsonl"
OUTPUT = Path("lab/depth-inputs/review-dev")
DAILY = ("dia-000/conversa", "dia-001/explicação", "dia-002/correção", "dia-003/retomada")


def _legal_refs(area: str) -> tuple[str, ...]:
  return tuple(
    f"{area}-dev-{n:02}/{action}" for n, action in enumerate(("citar-1",) * 3 + ("abster-0",))
  )


FAMILY = _legal_refs(FAMILIA.code)
PROTECTION = _legal_refs(MARIA_DA_PENHA.code)
SELECTED = (*DAILY, *FAMILY, *PROTECTION)
Evidence = dict[str, list[dict[str, str]]]


def _selected(rows: Sequence[Conversation]) -> list[Conversation]:
  """Keep the fixed representative held-out rows in their declared review order."""
  by_ref = {row.origin_ref: row for row in rows}
  missing = [ref for ref in SELECTED if ref not in by_ref]
  if missing:
    raise ValueError(f"missing held-out review rows: {missing}")
  return [by_ref[ref] for ref in SELECTED]


def _contextualized(row: Conversation, hits: Sequence[Hit]) -> Conversation:
  """Replace only a legal final user turn; all preceding dialogue remains byte-for-byte text."""
  turns = list(row.turns)
  role, text = turns[-2]
  if role != "user" or turns[-1][0] != "assistant":
    raise ValueError(f"{row.origin_ref} lacks a final user/assistant pair")
  turns[-2] = (role, with_context(question_of(text), hits))
  return Conversation(tuple(turns), row.source, row.origin_ref, row.license)


def build(data: Path, finder: Callable[[str], list[Hit]]) -> tuple[list[Conversation], Evidence]:
  """Build the twelve conversations and public retrieval evidence from the held-out set."""
  rows = _selected(load_conversations(data / INPUT))
  conversations = []
  evidence: Evidence = {}
  for row in rows:
    if row.origin_ref in DAILY:
      conversations.append(row)
      evidence[row.origin_ref] = []
      continue
    question = question_of(row.turns[-2][1])
    hits = finder(question)
    conversations.append(_contextualized(row, hits))
    evidence[row.origin_ref] = [asdict(hit) for hit in hits]
  return conversations, evidence


def write(data: Path) -> dict[str, object]:
  """Write reloadable review conversations and exact retrieved-hit evidence locally."""
  storage = CorpusStorage(data)
  finder = ChatSearch(data, data / "store/agathe.db", storage, load_encoder(data)).hits
  conversations, evidence = build(data, finder)
  folder = data / OUTPUT
  folder.mkdir(parents=True, exist_ok=True)
  dev = folder / "dev.jsonl"
  hits = folder / "hits.json"
  dev.write_bytes(conversation_bytes(conversations))
  hits.write_text(json.dumps(evidence, ensure_ascii=False, sort_keys=True), encoding="utf-8")
  return {"count": len(conversations), "dev_sha256": digest(dev), "hits_sha256": digest(hits)}


def main() -> None:
  """Build local transfer inputs from the configured data directory."""
  print(json.dumps(write(load_settings().data_dir), sort_keys=True))


if __name__ == "__main__":
  main()
