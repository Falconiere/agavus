"""Representative LoRA review inputs use only retrieval, never a gold passage."""

import json
from pathlib import Path

from agavus.model.law_search import Hit
from agavus.model.lora_dev import DAILY, FAMILY, PROTECTION, build
from agavus.model.sft import Conversation, save_conversations

EXPECTED_COUNT = 12


def _row(ref: str) -> Conversation:
  return Conversation(
    (
      ("user", "História."),
      ("assistant", "Resposta."),
      ("user", "Qual é a regra?"),
      ("assistant", "Citação."),
    ),
    "synthetic:dialogue",
    ref,
    "synthetic",
  )


def test_build_preserves_history_and_uses_only_finder_hits(tmp_path: Path) -> None:
  source = tmp_path / "lab/dialogues/sft"
  source.mkdir(parents=True)
  save_conversations(source / "dev.jsonl", [_row(ref) for ref in (*DAILY, *FAMILY, *PROTECTION)])
  hit = Hit("official", "Lei pública", "1", "Art. 1º Texto público.")

  rows, evidence = build(tmp_path, lambda _: [hit])

  assert len(rows) == EXPECTED_COUNT
  assert rows[0] == _row(DAILY[0])
  assert rows[4].turns[:2] == _row(FAMILY[0]).turns[:2]
  assert "[1] Lei pública, art. 1:" in rows[4].turns[-2][1]
  assert evidence[DAILY[0]] == []
  assert evidence[FAMILY[0]] == [
    json.loads(
      json.dumps({"origin_ref": "official", "name": "Lei pública", "number": "1", "text": hit.text})
    )
  ]
