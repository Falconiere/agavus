"""Lab writers and reviewers: CLIs by default, OpenRouter only when named."""

from functools import partial
from typing import cast

from agavus.model import openrouter
from agavus.model.dialogues.review_batch import call
from agavus.model.writers import REVIEWERS, WRITER, asker


def test_the_defaults_are_clis_and_no_writer_reviews_itself() -> None:
  assert WRITER not in openrouter.MODELS and WRITER not in REVIEWERS
  assert not set(REVIEWERS) & set(openrouter.MODELS)


def test_a_cli_name_runs_the_cli_and_an_openrouter_name_its_model() -> None:
  cli = cast(partial[tuple[str, str]], asker("Qwen", "s", "p", {}))
  assert cli.func is call and cli.args == ("Qwen", "s", "p", {})
  api = cast(partial[tuple[str, str]], asker("Flash", "s", "p", {}, "low"))
  assert api.func is openrouter.ask and api.args[0] == openrouter.MODELS["Flash"]
  assert api.args[-1] == "low"


def test_an_alias_runs_its_cli_with_its_model() -> None:
  sonnet = cast(partial[tuple[str, str]], asker("Sonnet", "s", "p", {}))
  assert sonnet.func is call and sonnet.args == ("Claude", "s", "p", {}, "claude-sonnet-5-5")
