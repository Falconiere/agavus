"""Who writes and reviews the lab's training rows: the subscription CLIs or OpenRouter.

The owner stopped OpenRouter for data generation (2026-12-05: credit running out), so the
defaults are the CLIs `review_batch.call` already runs in an empty folder with no tools: Qwen
(qwen4-max) and Muse write, Claude and Codex review, so no writer reviews its own rows. The
OpenRouter names (Flash, Gemma31, Qwen27, GrokAPI) still work when chosen explicitly.
"""

from collections.abc import Callable
from functools import partial
from subprocess import SubprocessError

from agavus.model import openrouter
from agavus.model.dialogues.review_batch import call

WRITER = "Qwen"
# Another model through one CLI: Muse's quota ran out on 2026-12-05, so Sonnet writes beside Qwen
# (Jev 0.56); Opus still reviews (12/12 against Sonnet's 10/12 as a reviewer).
ALIASES = {"Sonnet": ("Claude", "claude-sonnet-5-5")}
REVIEWERS = ("Claude", "Codex")
FAILURES = (openrouter.Failure, ValueError, KeyError, RuntimeError, OSError, SubprocessError)
type Ask = Callable[[], tuple[str, str]]


def asker(
  judge: str, system: str, payload: str, schema: dict[str, object], effort: str = openrouter.EFFORT
) -> Ask:
  """One call's source for `thinking.cached`: an OpenRouter model at `effort`, or a CLI."""
  if judge in openrouter.MODELS:
    return partial(openrouter.ask, openrouter.MODELS[judge], system, payload, schema, effort)
  if judge in ALIASES:
    cli, model = ALIASES[judge]
    return partial(call, cli, system, payload, schema, model)
  return partial(call, judge, system, payload, schema)
