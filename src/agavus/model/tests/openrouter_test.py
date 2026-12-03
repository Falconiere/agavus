"""OpenRouter teachers: the reply must follow the schema, come from the model asked for and
never from a host in China."""

import pytest

from agavus.model.openrouter import CHINA, body, served

SCHEMA: dict[str, object] = {"type": "object", "properties": {"resposta": {"type": "string"}}}
FLASH = "deepseek/deepseek-v4.1-flash"


def test_the_request_asks_for_the_schema_and_skips_china_and_data_collection() -> None:
  request = body(FLASH, "Responda só JSON.", "Pergunta?", SCHEMA)
  assert request["response_format"] == {
    "type": "json_schema",
    "json_schema": {"name": "answer", "strict": True, "schema": SCHEMA},
  }
  provider = request["provider"]
  assert isinstance(provider, dict)
  assert set(CHINA) <= set(provider["ignore"]) and provider["data_collection"] == "deny"


def test_the_served_model_and_host_are_checked() -> None:
  reply: dict[str, object] = {"model": f"{FLASH}-1017", "provider": "Together"}
  assert served(reply, FLASH) == f"{FLASH}-1017@Together"
  with pytest.raises(ValueError, match="host in China"):
    served({"model": FLASH, "provider": "Baidu"}, FLASH)
  with pytest.raises(ValueError, match="not"):
    served({"model": "qwen/qwen3.8-27b", "provider": "Together"}, FLASH)
