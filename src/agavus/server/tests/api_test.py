"""Exercise the REST endpoints over a loopback socket with a real CPU model."""

import json
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from threading import Thread
from wsgiref.simple_server import make_server
from wsgiref.types import WSGIApplication

import httpx
import pytest

from agavus.model.agathe import framed, start
from agavus.model.passages import Extractor
from agavus.model.report import SAMPLE_CHARS
from agavus.model.sft_context import NOT_FOUND
from agavus.model.tests.generation_test import TINY, TOKENIZER, silent
from agavus.model.tests.passages_test import EMENTA_HIT, GUARD, FixedFinder, KeywordReranker
from agavus.server.api import application, chat_prefix

CONFIG = replace(TINY, context=4)
MESSAGES = [
  {"role": "user", "text": "um papel"},
  {"role": "assistant", "text": "papel"},
  {"role": "user", "text": "um"},
]
TURNS = "<|user|>um papel<|end|><|assistant|>papel<|end|><|user|>um<|end|><|assistant|>"


@contextmanager
def serving(app: WSGIApplication) -> Iterator[httpx.Client]:
  """A loopback server for `app` and a client pointed at it."""
  with make_server("127.0.0.1", 0, app) as server:
    thread = Thread(target=server.serve_forever)
    thread.start()
    try:
      with httpx.Client(base_url=f"http://127.0.0.1:{server.server_port}") as client:
        yield client
    finally:
      server.shutdown()
      thread.join()


@pytest.fixture
def api() -> Iterator[httpx.Client]:
  with serving(application(start(TOKENIZER, CONFIG), "pequeno")) as client:
    yield client


def test_model_and_stream(api: httpx.Client) -> None:
  metadata = api.get("/api/model").json()
  assert metadata["name"] == "pequeno" and metadata["parameters"] > 0
  assert metadata["chat"] is False
  prefix = {"prefix": "um papel, outro papel e mais um papel"}
  with api.stream("POST", "/api/continue", json=prefix) as response:
    assert response.headers["content-type"] == "application/x-ndjson"
    events = [json.loads(line) for line in response.iter_lines()]
  metrics = events.pop()["metrics"]
  assert metrics["seconds"] > 0
  assert metrics["used"] == metrics["capacity"] == metadata["context"]
  assert metrics["characters"] == len("".join(event["text"] for event in events)) <= SAMPLE_CHARS


def test_invalid_requests(api: httpx.Client) -> None:
  assert api.get("/missing").is_client_error
  for body in [None, {}, {"prefix": 2}]:
    assert api.post("/api/continue", json=body).is_client_error


def test_missing_run_prevents_api_start(tmp_path: Path) -> None:
  result = subprocess.run(
    [sys.executable, "-m", "agavus.server", "--run", str(tmp_path)],
    capture_output=True,
    text=True,
    check=False,
  )
  assert result.returncode == 1 and str(tmp_path / "run.json") in result.stderr


def test_browser_page_and_assets_share_the_api_origin(api: httpx.Client) -> None:
  page = api.get("/")
  assert page.headers["content-type"].startswith("text/html")
  for asset, kind in (("chat.css", "text/css"), ("chat.js", "text/javascript")):
    assert f'"/{asset}"' in page.text
    response = api.get(f"/{asset}")
    assert response.status_code == httpx.codes.OK and response.content
    assert response.headers["content-type"].startswith(kind)
  assert api.get("/run.json").is_client_error


def _lines(app: WSGIApplication, messages: list[dict[str, str]]) -> list[str]:
  """Every JSON line `app` streams for one chat request."""
  body = {"messages": messages}
  with serving(app) as client, client.stream("POST", "/api/continue", json=body) as response:
    return list(response.iter_lines())


def test_chat_prefix_renders_turns_and_refuses_malformed_messages() -> None:
  assert chat_prefix(MESSAGES) == TURNS
  for messages in [[], MESSAGES[:2], [{"role": "x", "text": "um"}], "um"]:
    with pytest.raises(ValueError):
      chat_prefix(messages)


def test_a_chat_run_without_an_extractor_refuses_to_start() -> None:
  # Free generation is never served as a chat answer.
  with pytest.raises(ValueError, match="fetch-reranker"):
    application(silent(64), "conversa", chat=True)


def test_an_extractor_quotes_the_best_passage_without_generating() -> None:
  # The silent model would answer nothing; the quote comes from the extractor alone.
  extractor = Extractor(FixedFinder(), KeywordReranker())
  app = application(silent(64), "citacoes", chat=True, extractor=extractor)
  question = [{"role": "user", "text": "cria medidas fictícias de proteção"}]
  with serving(app) as client:
    assert client.get("/api/model").json()["chat"] is True
    for body in [{"prefix": "um"}, {"messages": MESSAGES[:2]}, {"messages": [{"role": "x"}]}]:
      assert client.post("/api/continue", json=body).is_client_error
  answer, event = [json.loads(line) for line in _lines(app, question)]
  assert answer == {"text": f"{EMENTA_HIT.text}\n\nFonte: {EMENTA_HIT.name}."}
  assert event["metrics"]["used"] == len(framed(TOKENIZER, chat_prefix(question))) - 1
  assert event["metrics"]["extractive"] is True and event["metrics"]["score"] > 0
  assert [source["origin_ref"] for source in event["sources"]] == [
    GUARD.origin_ref,
    EMENTA_HIT.origin_ref,
  ]
  off_topic = [{"role": "user", "text": "bolo de cenoura"}]
  assert json.loads(_lines(app, off_topic)[0]) == {"text": NOT_FOUND}
