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

from agavus.answer.compose import Answer
from agavus.corpus.statutes import STATUTES
from agavus.model.agathe import framed, start
from agavus.model.passages import Extractor
from agavus.model.report import SAMPLE_CHARS
from agavus.model.sft_context import NOT_FOUND
from agavus.model.tests.generation_test import TINY, TOKENIZER, silent
from agavus.model.tests.passages_test import EMENTA_HIT, FixedFinder, KeywordReranker
from agavus.model.tokenizer import encode
from agavus.retrieve.research import Passage
from agavus.server.api import (
  FLUENCY_PROMPTS,
  HELP,
  MAX_DOCUMENT_EXCERPT,
  MAX_DOCUMENT_TOKENS,
  application,
  chat_prefix,
  document_answer,
)

CONFIG = replace(TINY, context=4)
MESSAGES = [
  {"role": "user", "text": "um papel"},
  {"role": "assistant", "text": "papel"},
  {"role": "user", "text": "um"},
]
TURNS = "<|user|>um papel<|end|><|assistant|>papel<|end|><|user|>um<|end|><|assistant|>"


class FixedAnswerer:
  """A normal product answer path used to test local chat integration."""

  def answer(self, question: str) -> Answer:
    return Answer("accept-M", f"Regra citada para: {question}", ("Lei 11.340/2006, art. 19",))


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


def test_pilot_loader_is_advertised_as_a_separate_checkpoint_mode() -> None:
  result = subprocess.run(
    [sys.executable, "-m", "agavus.server", "--help"], capture_output=True, text=True, check=False
  )
  assert result.returncode == 0 and "--pilot" in result.stdout


def test_browser_page_and_assets_share_the_api_origin(api: httpx.Client) -> None:
  page = api.get("/")
  assert page.headers["content-type"].startswith("text/html")
  for asset, kind in (
    ("chat.css", "text/css"),
    ("chat.js", "text/javascript"),
    ("fluency.js", "text/javascript"),
  ):
    assert f'"/{asset}"' in page.text
    response = api.get(f"/{asset}")
    assert response.status_code == httpx.codes.OK and response.content
    assert response.headers["content-type"].startswith(kind)
  assert api.get("/run.json").is_client_error
  assert 'id="document-file"' in page.text


def test_document_upload_over_http_returns_a_verbatim_numbered_paragraph(
  api: httpx.Client,
) -> None:
  document = (
    "Início sem resposta.\n\nA agulha azul confirma a condição pedida.\n\nFim sem resposta."
  )
  with api.stream(
    "POST", "/api/document", json={"document": document, "question": "agulha azul"}
  ) as response:
    assert response.headers["content-type"] == "application/x-ndjson"
    answer, closing = [json.loads(line) for line in response.iter_lines()]
  expected = "A agulha azul confirma a condição pedida.\n\nFonte: documento, parágrafo 2."
  assert answer == {"text": expected}
  assert closing["metrics"]["document"] is True
  assert closing["metrics"]["document_tokens"] == len(encode(TOKENIZER, document))
  assert closing["sources"] == [
    {"name": "Documento enviado", "number": "2", "origin_ref": "document:2"}
  ]
  assert document_answer(silent(64), document, "pergunta sem frase")[:2] == (NOT_FOUND, [])


def test_document_retrieval_handles_one_million_tokens_at_each_position_and_rejects_more() -> None:
  needles = ("agulha início", "agulha meio", "agulha fim")
  empty = f"{needles[0]}\n\n\n\n{needles[1]}\n\n\n\n{needles[2]}"
  filler_count = (MAX_DOCUMENT_TOKENS - len(encode(TOKENIZER, empty))) // 4
  filler = "a " * filler_count
  document = f"{needles[0]}\n\n{filler}\n\n{needles[1]}\n\n{filler}\n\n{needles[2]}"
  while len(encode(TOKENIZER, document)) < MAX_DOCUMENT_TOKENS:
    document += " a"
  if len(encode(TOKENIZER, document)) > MAX_DOCUMENT_TOKENS:
    document = document[:-1]
  assert len(encode(TOKENIZER, document)) == MAX_DOCUMENT_TOKENS
  model = silent(64)
  for number, needle in zip((1, 3, 5), needles, strict=True):
    answer, sources, metrics = document_answer(model, document, needle)
    assert needle in answer and f"parágrafo {number}." in answer
    assert sources[0]["origin_ref"] == f"document:{number}"
    assert metrics["document_tokens"] == MAX_DOCUMENT_TOKENS
  with pytest.raises(ValueError, match=r"1.000.000"):
    document_answer(model, document + " a", needles[0])


def test_document_retrieval_defers_trivial_matches_and_bounds_a_long_paragraph() -> None:
  model = silent(64)
  trivial = "Que você tenha um bom dia."
  assert document_answer(model, trivial, "que você")[:2] == (NOT_FOUND, [])
  paragraph = "início " + ("x " * MAX_DOCUMENT_EXCERPT) + "agulha azul " + ("y " * 99)
  shown, sources, _ = document_answer(model, paragraph, "agulha azul")
  assert "agulha azul" in shown and len(shown) <= MAX_DOCUMENT_EXCERPT + 40
  assert sources == [{"name": "Documento enviado", "number": "1", "origin_ref": "document:1"}]


def test_fluency_endpoint_accepts_only_fixed_neutral_prompt_ids() -> None:
  extractor = Extractor(FixedFinder(), KeywordReranker())
  app = application(silent(64), "teste", chat=True, extractor=extractor)
  with serving(app) as client:
    assert client.post("/api/fluency", json={"prompt_id": "not-found"}).is_client_error
    arbitrary = {"prompt_id": "greeting", "prefix": "arbitrary"}
    assert client.post("/api/fluency", json=arbitrary).is_client_error
    events = [
      json.loads(line)
      for line in client.post("/api/fluency", json={"prompt_id": "greeting"}).iter_lines()
    ]
  assert FLUENCY_PROMPTS["greeting"]
  metrics = events[-1]["metrics"]
  assert metrics["fluency"] is True and metrics["generated"] is True
  assert metrics["prompt_id"] == "greeting" and metrics["greedy"] is True
  assert events[-1]["sources"] == []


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
  assert [source["origin_ref"] for source in event["sources"]] == [EMENTA_HIT.origin_ref]
  off_topic = [{"role": "user", "text": "bolo de cenoura"}]
  assert json.loads(_lines(app, off_topic)[0]) == {"text": NOT_FOUND}


def test_chat_uses_the_area_aware_answerer_and_its_actual_citation() -> None:
  app = application(silent(64), "citacoes", chat=True, answerer=FixedAnswerer())
  question = [{"role": "user", "text": "quero pedir medida protetiva"}]
  answer, event = [json.loads(line) for line in _lines(app, question)]
  assert answer == {"text": "Regra citada para: quero pedir medida protetiva"}
  assert event["metrics"]["answerer"] is True
  assert event["sources"] == [
    {
      "label": "Lei 11.340/2006, art. 19",
      "url": STATUTES[0].url,
      "name": "Lei 11.340/2006, art. 19",
      "number": "",
      "origin_ref": "Lei 11.340/2006, art. 19",
    }
  ]


def test_chat_research_mode_quotes_a_cited_private_index_passage() -> None:
  queries: list[str] = []

  class ResearchAnswerer(FixedAnswerer):
    def research(self, query: str) -> list[Passage]:
      queries.append(query)
      return [Passage("publication", "synthetic ref", "Trecho sobre guarda.", "Autoria sintética")]

  app = application(silent(64), "citacoes", chat=True, answerer=ResearchAnswerer())
  question = [{"role": "user", "text": "Pesquisar no acervo: guarda"}]
  answer, event = [json.loads(line) for line in _lines(app, question)]
  assert "Trecho sobre guarda." in answer["text"]
  assert queries == ["guarda"]
  assert event["sources"][0]["origin_ref"] == "synthetic ref"
  assert event["metrics"]["research"] is True
  assert event["metrics"]["used"] == 0


@pytest.mark.parametrize("question", ["como você pode me ajudar?", "o que você sabe?"])
def test_capability_requests_do_not_list_irrelevant_sources(question: str) -> None:
  app = application(silent(64), "citacoes", chat=True, answerer=FixedAnswerer())
  answer, event = [json.loads(line) for line in _lines(app, [{"role": "user", "text": question}])]
  assert answer == {"text": HELP}
  assert event["sources"] == []
