"""The page is one self-contained document whose script and skeleton agree with each other."""

import re

import pytest

from agavus.status import page_chart, page_log, page_session, page_style, page_time
from agavus.status.page import PAGE, POLICY

SCRIPTS = "".join(
  (
    page_time.TIME_SCRIPT,
    page_chart.CHART_SCRIPT,
    page_log.LOG_SCRIPT,
    page_session.SESSION_SCRIPT,
  )
)
SKELETON = PAGE[: PAGE.index("<script>")]
# Facts are filled through `$(`${id}-k`)`, so their ids are built here instead of matched.
FACT_IDS = {f"{fact}-{part}" for fact in ("eta", "time", "cost") for part in ("k", "v", "s")}


def test_page_is_self_contained_with_no_remote_asset() -> None:
  assert "http://" not in PAGE
  assert "https://" not in PAGE
  assert not re.search(r"<script[^>]*\ssrc=|<link\s|@import|<img|<iframe", PAGE)
  assert not re.search(r"url\((?!#)", PAGE)  # only same-document references such as url(#fade)
  assert f'content="{POLICY}"' in PAGE
  assert "default-src 'none'" in POLICY
  assert "connect-src 'self'" in POLICY


def test_every_template_marker_was_replaced() -> None:
  assert not re.search(r"/\*[A-Z_]+\*/", PAGE)
  assert PAGE.startswith("<!doctype html>")
  assert PAGE.count("<script>") == 1


def test_page_is_one_focused_view_in_the_requested_order() -> None:
  order = [
    'id="pill"',
    'id="hero"',
    'id="stepper"',
    "Is the model learning?",
    "Live log",
    'id="source"',
  ]
  positions = [PAGE.index(marker) for marker in order]
  assert positions == sorted(positions)
  assert "Agathe training" in PAGE
  assert "refreshes every second" in SKELETON
  assert re.findall(r'data-filter="(\w+)"', PAGE) == ["all", "mac", "gpu"]


@pytest.mark.parametrize(
  "removed",
  [
    "Memorization",
    "Candidates",
    "Open items",
    "Technical details",
    "Box session log",
    "Local jobs",
    "Unified store",
    "Repository",
    "research index",
    "Reviewed dialogues",
    "Live training",
    "/api/status?fast=1",
  ],
)
def test_removed_panels_do_not_come_back(removed: str) -> None:
  assert removed not in PAGE


def test_every_element_the_script_looks_up_exists_in_the_skeleton() -> None:
  looked_up = set(re.findall(r'\$\("([\w-]+)"\)', SCRIPTS)) | FACT_IDS
  present = set(re.findall(r'id="([\w-]+)"', SKELETON))
  assert looked_up - present == set()
  assert len(re.findall(r'id="([\w-]+)"', SKELETON)) == len(present)  # ids are unique


def test_untrusted_text_only_enters_through_text_content() -> None:
  assert PAGE.count("innerHTML") == 1
  assert '$("plot").innerHTML = chartSvg(chart.model);' in PAGE
  for sink in ("insertAdjacentHTML", "outerHTML", "document.write", "eval(", "new Function"):
    assert sink not in PAGE
  assert 'make("span", "m", entry.text)' in PAGE


def test_polling_cadence_never_blocks_the_live_view() -> None:
  assert "setInterval(pollLive, 1000);" in PAGE
  assert "setInterval(pollMachines, 30000);" in PAGE
  assert "setInterval(paint, 1000);" in PAGE  # times tick without refetching
  assert "if (inFlight.has(name)) return;" in PAGE
  assert '"/api/live"' in PAGE
  assert '"/api/status"' in PAGE
  assert "const STALE_SECONDS = 120;" in PAGE
  assert "Run the same command again to resume it." in PAGE


def test_time_and_numbers_are_formatted_for_people() -> None:
  for helper in ("clock", "when", "ago", "span", "money", "loss"):
    assert f"function {helper}(" in PAGE or f"const {helper} = " in PAGE
  assert "toISOString" not in PAGE
  assert "toLocaleString" not in PAGE
  assert "toFixed(3)" in PAGE  # loss to three decimals
  assert "toFixed(2)" in PAGE  # money to two decimals


def test_styles_support_both_schemes_motion_preferences_and_keyboards() -> None:
  assert "prefers-color-scheme: dark" in page_style.STYLE
  assert "prefers-reduced-motion: reduce" in page_style.STYLE
  assert ":focus-visible" in page_style.STYLE
  assert 'name="viewport"' in SKELETON
  assert 'lang="en"' in SKELETON
  assert 'aria-live="polite"' in SKELETON
  assert 'role="log"' in SKELETON
  assert 'role="progressbar"' in SKELETON
  assert "aria-pressed" in SKELETON


def test_stepper_covers_every_status_with_an_icon_and_the_log_marks_its_source() -> None:
  for status in ("done", "skipped", "running", "failed"):
    assert f".stage.{status} .ico" in page_style.STYLE
  assert "\\21B7" in page_style.STYLE  # skipped
  assert "MAC" in page_log.LOG_SCRIPT
  assert "GPU" in page_log.LOG_SCRIPT


def test_without_a_session_the_hero_shows_only_while_a_gpu_bills() -> None:
  assert 'show($("hero"), !d || d.state === "invalid" || rented().length > 0);' in PAGE
  assert 'show($("hero"), true);' in PAGE
