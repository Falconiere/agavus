"""Lab teachers and reviewers served through OpenRouter (owner's choice, 2026-12-03).

The subscription CLIs (`dialogues.review_batch.call`) run a few calls at a time and stall; an
OpenAI-compatible API answers many at once for cents. Requests ask for the caller's JSON schema,
skip hosts in China (the owner's rule for GPU machines applies to teachers too) and use only
providers that do not train on the data. Every call adds its tokens and US$ to `USAGE`.
"""

import json
from threading import Lock

import httpx

from agavus.config.settings import load_settings
from agavus.model.teacher import Teacher, Usage, content, reply

ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
MODELS = {
  "Flash": "deepseek/deepseek-v4.1-flash",
  "Gemma31": "google/gemma-4-31b-it",
  "Qwen27": "qwen/qwen3.8-27b",
}
CHINA = ("deepseek", "baidu", "alibaba", "siliconflow")  # provider slugs hosted in China
TIMEOUT = 180.0
MAX_TOKENS = 4000
USAGE = Usage()
_LOCK = Lock()


def body(model: str, system: str, payload: str, schema: dict[str, object]) -> dict[str, object]:
  """One chat-completions request that must answer in the given JSON schema."""
  return {
    "model": model,
    "max_tokens": MAX_TOKENS,
    "messages": [{"role": "system", "content": system}, {"role": "user", "content": payload}],
    "response_format": {
      "type": "json_schema",
      "json_schema": {"name": "answer", "strict": True, "schema": schema},
    },
    "provider": {"ignore": list(CHINA), "data_collection": "deny", "require_parameters": True},
  }


def served(data: dict[str, object], model: str) -> str:
  """`model@provider` of a reply; refuses a different model or a host in China."""
  name, host = str(data.get("model", "")), str(data.get("provider", ""))
  if not name.startswith(model):
    raise ValueError(f"OpenRouter served {name!r}, not {model!r}")
  if any(slug in host.lower() for slug in CHINA):
    raise ValueError(f"OpenRouter routed to {host!r}, a host in China")
  return f"{name}@{host}"


def ask(chosen: str, system: str, payload: str, schema: dict[str, object]) -> tuple[str, str]:
  """One reply from an OpenRouter model: (model@provider, raw JSON text)."""
  key = load_settings().openrouter_api_key
  if not key:
    raise RuntimeError("OPENROUTER_API_KEY is not set")
  usage = Usage()
  request = body(chosen, system, payload, schema)
  with httpx.Client(timeout=TIMEOUT) as client:
    data = reply(Teacher(client, key, endpoint=ENDPOINT), request, usage)
  with _LOCK:
    USAGE.calls += usage.calls
    USAGE.prompt_tokens += usage.prompt_tokens
    USAGE.completion_tokens += usage.completion_tokens
    USAGE.dollars += usage.dollars
  text = content(data)
  json.loads(text)  # a reply that is not JSON fails here and is retried on the next run
  return served(data, chosen), text


def spent() -> str:
  """The running total, for the end of a run."""
  return (
    f"OpenRouter: {USAGE.calls} calls, {USAGE.prompt_tokens:,} in, "
    f"{USAGE.completion_tokens:,} out, US$ {USAGE.dollars:.4f}"
  )
