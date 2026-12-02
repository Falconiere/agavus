"""Tests for the live document, the machines document, routing and the HTTP server."""

import json
import threading
from collections.abc import Callable
from dataclasses import replace
from datetime import date
from functools import partial
from http import HTTPStatus
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import cast

import pytest

from agavus.config.settings import Settings
from agavus.status.api import (
  HTML_TYPE,
  JSON_TYPE,
  Sources,
  StatusHandler,
  live_payload,
  respond,
  sources_from,
)
from agavus.status.page import PAGE
from agavus.status.session import NO_SESSION, SESSION, STAGE_KEYS
from agavus.status.tests.collect_test import ROW, SECRETS
from agavus.status.tests.session_test import DOCUMENT, TRAINING, write_session

MACHINE = ROW | SECRETS
type Fish = Callable[[str, int], None]


def _sources(root: Path) -> Sources:
  return Sources(data_dir=root / "data")


def _document(message: str) -> dict[str, object]:
  return {**DOCUMENT, "message": message}


def test_live_document_names_its_source_and_holds_the_session_and_jobs(tmp_path: Path) -> None:
  document = live_payload(_sources(tmp_path))

  assert set(document) == {"generated_at", "source", "training_session", "jobs"}
  assert document["jobs"] == []
  assert document["source"] == str(tmp_path / "data" / SESSION)
  assert document["training_session"] == {"state": "empty", "reason": NO_SESSION}


def test_live_route_streams_the_session_and_its_log_every_poll(tmp_path: Path) -> None:
  write_session(tmp_path / "data", _document("Training: step 120 of 965"))
  first = json.loads(respond("/api/live", _sources(tmp_path))[2])["training_session"]

  write_session(tmp_path / "data", _document("Training: step 121 of 965"))
  status, kind, body = respond("/api/live", _sources(tmp_path))
  second = json.loads(body)["training_session"]

  assert (status, kind) == (HTTPStatus.OK, JSON_TYPE)
  assert first["state"] == second["state"] == "ready"
  assert first["session"]["message"] == "Training: step 120 of 965"
  assert second["session"]["message"] == "Training: step 121 of 965"
  assert first["session"]["training"]["total_steps"] == TRAINING["total_steps"]
  assert len(first["session"]["stages"]) == len(STAGE_KEYS)
  assert first["session"]["log"] == DOCUMENT["log"]


def test_live_route_never_waits_on_the_provider(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  monkeypatch.setenv("PATH", str(tmp_path))  # no `fish`: a provider call would be unavailable

  document = json.loads(respond("/api/live", _sources(tmp_path))[2])

  assert "gpu" not in document


def test_status_route_lists_machines_without_connection_details(tmp_path: Path, fish: Fish) -> None:
  fish(json.dumps({"data": [MACHINE]}), 0)

  status, kind, body = respond("/api/status", _sources(tmp_path))
  document = json.loads(body)

  assert (status, kind) == (HTTPStatus.OK, JSON_TYPE)
  assert set(document) == {"generated_at", "gpu"}
  assert document["gpu"]["available"] is True
  assert document["gpu"]["instances"] == [ROW]
  assert "203.0.113.7" not in body.decode()
  assert "token-4f9c" not in body.decode()


def test_status_route_explains_an_unreachable_provider_as_json(tmp_path: Path, fish: Fish) -> None:
  fish("", 7)

  status, _, body = respond("/api/status?fast=1", _sources(tmp_path))
  gpu = cast(dict[str, object], json.loads(body)["gpu"])

  assert status == HTTPStatus.OK
  assert gpu["available"] is False
  assert gpu["reason"] == "GPU Brasil request failed (exit 7); key set?"


def test_page_and_unknown_routes(tmp_path: Path) -> None:
  status, kind, body = respond("/", _sources(tmp_path))
  assert (status, kind, body) == (HTTPStatus.OK, HTML_TYPE, PAGE.encode())
  assert respond("/nope", _sources(tmp_path))[0] == HTTPStatus.NOT_FOUND
  assert respond("/api/removed-panel", _sources(tmp_path))[0] == HTTPStatus.NOT_FOUND


def test_server_answers_over_http_with_no_store_caching(tmp_path: Path) -> None:
  write_session(tmp_path / "data", _document("Training: step 120 of 965"))
  handler = partial(StatusHandler, sources=_sources(tmp_path))
  with ThreadingHTTPServer(("127.0.0.1", 0), handler) as httpd:
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
      connection = HTTPConnection("127.0.0.1", httpd.server_port, timeout=10)
      connection.request("GET", "/api/live")
      live = connection.getresponse()
      document = json.loads(live.read())
      connection.request("GET", "/")
      page = connection.getresponse()
      page_body = page.read()
      connection.close()
    finally:
      httpd.shutdown()
      thread.join(timeout=10)

  assert live.status == HTTPStatus.OK
  assert live.getheader("Cache-Control") == "no-store"
  assert document["training_session"]["session"]["message"] == "Training: step 120 of 965"
  assert (page.status, page_body) == (HTTPStatus.OK, PAGE.encode())


def test_sources_from_resolves_relative_and_absolute_data_dirs(tmp_path: Path) -> None:
  settings = Settings(
    name="world",
    data_dir=Path("data"),
    data_start=date(2020, 1, 1),
    datajud_api_key="key",
  )

  assert sources_from(settings, root=tmp_path).data_dir == tmp_path / "data"
  absolute = replace(settings, data_dir=tmp_path / "elsewhere")
  assert sources_from(absolute, root=Path("/unused")).data_dir == tmp_path / "elsewhere"
