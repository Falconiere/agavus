"""Tests for the status payload, routing and page (no socket is bound)."""

import json
from dataclasses import replace
from datetime import date
from http import HTTPStatus
from pathlib import Path
from typing import cast

from agavus.config.settings import Settings
from agavus.status.api import (
  FLUENCY_UNSET,
  HTML_TYPE,
  JSON_TYPE,
  Sources,
  payload,
  respond,
  sources_from,
)
from agavus.status.page import PAGE, PANELS

FAST_PANELS = {"repository", "store", "candidates", "memorization", "open_items", "jobs"}
FLUENCY_PANELS = ("candidates", "memorization", "open_items")


def _sources(root: Path) -> Sources:
  return Sources(root=root, data_dir=root / "data", fluency_dir=root / "fluency")


def test_fast_payload_has_documented_keys_and_no_slow_part(tmp_path: Path) -> None:
  document = json.loads(json.dumps(payload(_sources(tmp_path), fast_only=True)))
  assert set(document) == {"generated_at", "fast", "slow"}
  assert document["slow"] is None
  assert set(document["fast"]) == FAST_PANELS
  assert document["fast"]["store"]["error"]


def test_status_route_honours_fast_query(tmp_path: Path) -> None:
  status, kind, body = respond("/api/status?fast=1", _sources(tmp_path))
  assert (status, kind) == (HTTPStatus.OK, JSON_TYPE)
  assert json.loads(body)["slow"] is None


def test_page_and_unknown_routes(tmp_path: Path) -> None:
  status, kind, body = respond("/", _sources(tmp_path))
  assert (status, kind, body) == (HTTPStatus.OK, HTML_TYPE, PAGE.encode())
  assert respond("/nope", _sources(tmp_path))[0] == HTTPStatus.NOT_FOUND


def test_page_shows_every_panel_in_order_without_remote_assets() -> None:
  assert set(PANELS) == FAST_PANELS | {"gpu", "box"}
  positions = [PAGE.index(f'id="panel-{name}"') for name in PANELS]
  assert positions == sorted(positions)
  assert "http://" not in PAGE
  assert "https://" not in PAGE


def test_unset_workspace_degrades_only_its_own_panels(tmp_path: Path) -> None:
  sources = Sources(root=tmp_path, data_dir=tmp_path / "data", fluency_dir=None)
  fast = cast(dict[str, object], payload(sources, fast_only=True)["fast"])
  assert set(fast) == FAST_PANELS
  for name in FLUENCY_PANELS:
    panel = cast(dict[str, object], fast[name])
    assert panel["error"] == FLUENCY_UNSET


def test_sources_from_resolves_relative_paths(tmp_path: Path) -> None:
  settings = Settings(
    name="world",
    data_dir=Path("data"),
    data_start=date(2020, 1, 1),
    datajud_api_key="key",
  )
  assert sources_from(settings, root=tmp_path).fluency_dir is None
  moved = replace(settings, fluency_dir=Path("../ptbr-fluency"))
  resolved = sources_from(moved, root=tmp_path)
  assert resolved.data_dir == tmp_path / "data"
  assert resolved.fluency_dir == tmp_path / "../ptbr-fluency"
