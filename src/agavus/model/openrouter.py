"""Lab teachers and reviewers served through OpenRouter (owner's choice, 2026-12-03).

The subscription CLIs (`dialogues.review_batch.call`) run a few calls at a time and stall; an
OpenAI-compatible API answers many at once for cents. The official OpenAI client talks to
OpenRouter (connection pooling, `Retry-After` on 429/503); OpenRouter-only fields go in
`extra_body`. Requests ask for the caller's JSON schema, skip hosts in China (the owner's rule
for GPU machines applies to teachers too) and providers that may keep the data, and prefer the
fastest hosts. A slow call is not retried: it fails after `TIMEOUT` and the cache redoes it on
the next run. One `session_id` per model and system prompt keeps a prompt on one provider, so
the providers' automatic prefix caching (DeepSeek, Gemini) reuses the system prompt. Every call
adds its tokens, cached tokens, US$ and seconds to `USAGE`.
"""

import hashlib
import json
import time
from dataclasses import dataclass
from functools import cache
from threading import Lock

from openai import APIError, OpenAI
from openai.types.chat import ChatCompletion

from agavus.config.settings import load_settings

BASE_URL = "https://openrouter.ai/api/v1"
MODELS = {
  "Flash": "deepseek/deepseek-v4.1-flash",
  "Gemma31": "google/gemma-4-31b-it",
  "Qwen27": "qwen/qwen3.8-27b",
  # The Grok CLI runs on Cursor-managed inference, which refuses a JSON schema (2026-12-04).
  "GrokAPI": "x-ai/grok-4.7",
}
# Tried in order when a model errors or is down (OpenRouter's `models` list), in the same call.
# The Auto Router was measured and not adopted (2026-12-03): it turned reasoning on (14.7 s a
# call against 0.7-1.3 s) and picks models unpredictably, which breaks the prompt-salted cache.
BACKUPS = {
  MODELS["Flash"]: (MODELS["Gemma31"],),
  MODELS["Gemma31"]: (MODELS["Flash"],),
  MODELS["Qwen27"]: (MODELS["Flash"],),
  MODELS["GrokAPI"]: (MODELS["Gemma31"],),
}
REASONING_ONLY = {MODELS["GrokAPI"]}  # 400 "Reasoning is mandatory" with effort none (2026-12-04)
CHINA = ("deepseek", "baidu", "alibaba", "siliconflow")  # provider slugs hosted in China
TIMEOUT = 45.0
RETRIES = 1  # only for 429/5xx/connection errors, after `Retry-After`; never for slowness
MAX_TOKENS = 4000
# Flash spends ~3,000 reasoning tokens (23 s) per call at its default; without reasoning it
# named the needed articles in 0.7 s (2026-12-03), so reasoning is opt-in per call.
EFFORT = "none"
Failure = APIError  # timeouts, refused or failed requests; callers skip, never wait


@dataclass
class Usage:
  """What the OpenRouter calls of this process cost so far."""

  calls: int = 0
  prompt_tokens: int = 0
  cached_tokens: int = 0
  completion_tokens: int = 0
  dollars: float = 0.0
  seconds: float = 0.0


USAGE = Usage()
_LOCK = Lock()


def has_key() -> bool:
  """Whether OpenRouter calls can be made at all."""
  return bool(load_settings().openrouter_api_key)


@cache
def client() -> OpenAI:
  """One pooled, thread-safe client for the process."""
  key = load_settings().openrouter_api_key
  if not key:
    raise RuntimeError("OPENROUTER_API_KEY is not set")
  return OpenAI(base_url=BASE_URL, api_key=key, timeout=TIMEOUT, max_retries=RETRIES)


def routing(model: str, system: str, effort: str) -> dict[str, object]:
  """OpenRouter-only request fields: where it may run, how hard it thinks, its cache session."""
  session = hashlib.sha256(f"{model}\n{system}".encode()).hexdigest()[:32]
  return {
    "provider": {
      "ignore": list(CHINA),
      "data_collection": "deny",
      "require_parameters": True,
      "sort": "throughput",
    },
    "reasoning": {"effort": effort},
    "session_id": session,
    "models": [model, *BACKUPS.get(model, ())],
  }


def served(response: ChatCompletion, model: str) -> str:
  """`model@provider` of a reply; refuses a model outside the request's list or a China host."""
  host = str((response.model_extra or {}).get("provider", ""))
  if not any(response.model.startswith(m) for m in (model, *BACKUPS.get(model, ()))):
    raise ValueError(f"OpenRouter served {response.model!r}, not {model!r}")
  if any(slug in host.lower() for slug in CHINA):
    raise ValueError(f"OpenRouter routed to {host!r}, a host in China")
  return f"{response.model}@{host}"


def text(response: ChatCompletion) -> str:
  """The reply's JSON text; an empty, cut or non-JSON reply raises so the cache redoes it."""
  choice = response.choices[0] if response.choices else None
  content = choice.message.content if choice else None
  if choice is None or choice.finish_reason != "stop" or not content:
    reason = choice.finish_reason if choice else "no choice"
    raise ValueError(f"OpenRouter reply unusable ({reason})")
  json.loads(content)
  return content


def _count(response: ChatCompletion, seconds: float) -> None:
  spent = response.usage
  with _LOCK:
    USAGE.calls += 1
    USAGE.seconds += seconds
    if spent is not None:
      details = spent.prompt_tokens_details
      USAGE.prompt_tokens += spent.prompt_tokens
      USAGE.completion_tokens += spent.completion_tokens
      USAGE.cached_tokens += (details.cached_tokens or 0) if details else 0
      USAGE.dollars += float((spent.model_extra or {}).get("cost") or 0.0)


def ask(
  chosen: str, system: str, payload: str, schema: dict[str, object], effort: str = EFFORT
) -> tuple[str, str]:
  """One reply from an OpenRouter model: (model@provider, raw JSON text)."""
  if chosen in REASONING_ONLY and effort == "none":
    effort = "low"  # these endpoints refuse a call with reasoning off
  began = time.monotonic()
  response = client().chat.completions.create(
    model=chosen,
    max_tokens=MAX_TOKENS,
    messages=[{"role": "system", "content": system}, {"role": "user", "content": payload}],
    response_format={
      "type": "json_schema",
      "json_schema": {"name": "answer", "strict": True, "schema": schema},
    },
    extra_body=routing(chosen, system, effort),
  )
  _count(response, time.monotonic() - began)
  return served(response, chosen), text(response)


def spent() -> str:
  """The running total, for the end of a run."""
  calls = max(USAGE.calls, 1)
  return (
    f"OpenRouter: {USAGE.calls} calls, {USAGE.prompt_tokens:,} in "
    f"({USAGE.cached_tokens:,} cached), {USAGE.completion_tokens:,} out, "
    f"US$ {USAGE.dollars:.4f}, {USAGE.seconds / calls:.1f} s per call"
  )
