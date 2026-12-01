"""HTTP handler for the status dashboard: the page at / and panel JSON at /api/status."""

import json
from contextlib import suppress
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from socket import socket
from socketserver import BaseServer
from urllib.parse import parse_qs, urlsplit

from agavus.config.settings import Settings
from agavus.status import collect
from agavus.status.depth_pilot import activity, dialogue_progress, pilot, training
from agavus.status.page import PAGE
from agavus.status.progress import pipeline
from agavus.status.session import session

ROOT = Path(__file__).resolve().parents[3]
JSON_TYPE = "application/json; charset=utf-8"
HTML_TYPE = "text/html; charset=utf-8"
FLUENCY_UNSET = "AGAVUS_FLUENCY_DIR is not set, so the fluency panels have nothing to read"


@dataclass(frozen=True)
class Sources:
  """Where the collectors read from: the repository, its data dir and the fluency workspace."""

  root: Path
  data_dir: Path
  fluency_dir: Path | None


def sources_from(settings: Settings, root: Path = ROOT) -> Sources:
  """Resolve the configured folders; relative ones are taken from the repository root."""
  fluency = settings.fluency_dir
  return Sources(
    root=root,
    data_dir=root / settings.data_dir,
    fluency_dir=None if fluency is None else root / fluency,
  )


def _fluency_panels(fluency: Path | None) -> dict[str, object]:
  """The three panels that read the fluency workspace; unset config degrades to one message."""
  if fluency is not None:
    return {
      "candidates": asdict(collect.candidates(fluency)),
      "memorization": asdict(collect.memorization(fluency)),
      "open_items": asdict(collect.open_items(fluency)),
    }
  return {
    "candidates": asdict(collect.Candidates(error=FLUENCY_UNSET)),
    "memorization": asdict(collect.Memorization(error=FLUENCY_UNSET)),
    "open_items": asdict(collect.OpenItems(error=FLUENCY_UNSET)),
  }


def payload(sources: Sources, *, fast_only: bool) -> dict[str, object]:
  """The status document; `fast_only` skips the slow GPU and box collectors (slow=None)."""
  fast = {
    "pipeline": pipeline(sources.data_dir),
    "depth_pilot": pilot(sources.data_dir) | {"activity": activity(sources.data_dir)},
    "fluency_training": training(sources.data_dir)
    | {"dialogue_progress": dialogue_progress(sources.data_dir)},
    "repository": asdict(collect.repository(sources.root)),
    "store": asdict(collect.store(sources.data_dir)),
    **_fluency_panels(sources.fluency_dir),
    "jobs": asdict(collect.jobs()),
  }
  slow: dict[str, object] | None = None
  if not fast_only:
    listing = collect.gpu()
    slow = {"gpu": asdict(listing), "box": asdict(collect.box(listing))}
  stamp = datetime.now(UTC).isoformat(timespec="seconds")
  return {"generated_at": stamp, "fast": fast, "slow": slow}


def live_payload(sources: Sources) -> dict[str, object]:
  """Live file-only status; it deliberately bypasses the ordinary dashboard collectors."""
  return {
    "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
    "depth_pilot": pilot(sources.data_dir),
    "activity": activity(sources.data_dir),
    "fluency_training": training(sources.data_dir),
    "dialogue_progress": dialogue_progress(sources.data_dir),
    "training_session": session(sources.data_dir),
  }


def _json(document: dict[str, object]) -> bytes:
  return json.dumps(document, ensure_ascii=False).encode()


def respond(target: str, sources: Sources) -> tuple[HTTPStatus, str, bytes]:
  """Status, content type and body for a GET of `target` (path plus query string)."""
  parts = urlsplit(target)
  if parts.path == "/":
    return HTTPStatus.OK, HTML_TYPE, PAGE.encode()
  if parts.path == "/api/status":
    fast_only = parse_qs(parts.query).get("fast") == ["1"]
    return HTTPStatus.OK, JSON_TYPE, _json(payload(sources, fast_only=fast_only))
  if parts.path == "/api/live":
    return HTTPStatus.OK, JSON_TYPE, _json(live_payload(sources))
  return HTTPStatus.NOT_FOUND, JSON_TYPE, _json({"error": "not found"})


class StatusHandler(BaseHTTPRequestHandler):
  """Answer GET / and /api/status; any failure becomes a JSON 500, never an exception."""

  def __init__(
    self,
    request: socket,
    client_address: tuple[str, int],
    server: BaseServer,
    *,
    sources: Sources,
  ) -> None:
    self.sources = sources
    super().__init__(request, client_address, server)

  # http.server dispatches on this exact method name.
  def do_GET(self) -> None:
    """Send the page or the status JSON with no-store caching."""
    try:
      status, kind, body = respond(self.path, self.sources)
    except Exception as error:  # a request must never crash the handler thread
      failure: dict[str, object] = {"error": f"status failed: {type(error).__name__}"}
      status, kind, body = HTTPStatus.INTERNAL_SERVER_ERROR, JSON_TYPE, _json(failure)
    with suppress(OSError):  # the browser may close the tab mid-response
      self.send_response(status)
      self.send_header("Content-Type", kind)
      self.send_header("Cache-Control", "no-store")
      self.send_header("Content-Length", str(len(body)))
      self.end_headers()
      self.wfile.write(body)
