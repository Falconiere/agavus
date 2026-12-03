"""OpenRouter teachers: the reply must come from the model asked for, never from a host in
China, and be usable JSON; requests keep one cache session per model and system prompt."""

import pytest
from openai.types.chat import ChatCompletion

from agavus.model.openrouter import CHINA, routing, served, text

FLASH = "deepseek/deepseek-v4.1-flash"


def _reply(model: str, host: str, content: str | None, finish: str = "stop") -> ChatCompletion:
  # The shape OpenRouter returns (docs: chat completions response with provider and usage).
  return ChatCompletion.model_validate(
    {
      "id": "gen-1",
      "object": "chat.completion",
      "created": 1,
      "model": model,
      "provider": host,
      "choices": [
        {
          "index": 0,
          "finish_reason": finish,
          "message": {"role": "assistant", "content": content},
        }
      ],
      "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "cost": 0.0001},
    }
  )


def test_routing_skips_china_and_data_keepers_and_keeps_one_cache_session() -> None:
  fields = routing(FLASH, "Responda só JSON.", "none")
  provider = fields["provider"]
  assert isinstance(provider, dict)
  assert set(CHINA) <= set(provider["ignore"]) and provider["data_collection"] == "deny"
  assert fields["reasoning"] == {"effort": "none"} and fields["models"] == [
    FLASH,
    "google/gemma-4-31b-it",
  ]
  assert fields["session_id"] == routing(FLASH, "Responda só JSON.", "low")["session_id"]
  assert fields["session_id"] != routing(FLASH, "Outro prompt.", "none")["session_id"]


def test_the_served_model_and_host_are_checked() -> None:
  assert served(_reply(f"{FLASH}-1017", "Together", "{}"), FLASH) == f"{FLASH}-1017@Together"
  with pytest.raises(ValueError, match="host in China"):
    served(_reply(FLASH, "Baidu", "{}"), FLASH)
  backup = "google/gemma-4-31b-it"
  assert served(_reply(backup, "Modal", "{}"), FLASH) == f"{backup}@Modal"  # a listed fallback
  with pytest.raises(ValueError, match="not"):
    served(_reply("qwen/qwen3.8-27b", "Together", "{}"), FLASH)


def test_empty_cut_or_broken_replies_are_refused() -> None:
  assert text(_reply(FLASH, "Together", '{"resposta": "ok"}')) == '{"resposta": "ok"}'
  for content, finish in ((None, "stop"), ('{"resposta": "o', "length"), ("não é JSON", "stop")):
    with pytest.raises(ValueError):
      text(_reply(FLASH, "Together", content, finish))
