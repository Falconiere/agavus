"""Reading GPU Brasil replies through an interactive shell that may print around the body."""

import pytest

from agavus.gpu.provider import ProviderError, _json


def test_the_body_is_read_even_with_shell_output_around_it() -> None:
  assert _json('Welcome to fish\n{"data": []}\n{"notice": "later"}\n') == {"data": []}


def test_a_reply_without_a_json_object_is_refused() -> None:
  with pytest.raises(ProviderError):
    _json("Welcome to fish\n")
