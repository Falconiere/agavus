"""Envelope fixtures for tool-free batch-review normalization."""

import json

import pytest

from agavus.model.dialogues.review_batch import envelope, normalize


def _scores() -> dict[str, object]:
  return {"scores": [{"id": 0, "fluency": 4, "adequacy": 5, "supported": True, "reason": "trecho"}]}


@pytest.mark.parametrize("judge", ("Muse", "Claude", "Qwen", "Grok"))
def test_actual_envelopes_keep_only_final_scores(judge: str) -> None:
  scores = _scores()
  raw: object
  if judge == "Muse":
    raw = scores
  elif judge == "Claude":
    raw = {"modelUsage": {"claude-opus-5-5": {}}, "structured_output": scores}
  elif judge == "Qwen":
    raw = [
      {"subtype": "success", "stats": {"models": {"qwen4-max": {}}}, "result": json.dumps(scores)}
    ]
  else:
    raw = {
      "stopReason": "end_turn",
      "modelUsage": {"grok-4.7-build": {}},
      "text": json.dumps(scores),
    }
  _, final = envelope(judge, json.dumps(raw))
  result = normalize(final, 1)
  assert result[0].reason == "trecho"
