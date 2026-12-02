"""HTTP handler for the status dashboard: the page at /, the live session JSON and the machines."""

import json
from contextlib import suppress
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from socket import socket
from socketserver import BaseServer
from urllib.parse import urlsplit

from agavus.config.settings import Settings
from agavus.status import collect
from agavus.status.jobs import jobs
from agavus.status.page import PAGE
from agavus.status.session import SESSION, session

ROOT = Path(__file__).resolve().parents[3]
JSON_TYPE = "application/json; charset=utf-8"
HTML_TYPE = "text/html; charset=utf-8"


@dataclass(frozen=True)
class Sources:
  """Where the dashboard reads from: the data dir that holds the session file."""

  data_dir: Path


def sources_from(settings: Settings, root: Path = ROOT) -> Sources:
  """Resolve the configured data dir; a relative one is taken from the repository root."""
  return Sources(data_dir=root / settings.data_dir)


def payload() -> dict[str, object]:
  """The slow document (the rented machines, i.e. what is billing); it calls the provider."""
  stamp = datetime.now(UTC).isoformat(timespec="seconds")
  return {"generated_at": stamp, "gpu": asdict(collect.gpu())}


def live_payload(sources: Sources) -> dict[str, object]:
  """The 1 s document: only the session file is read, so it never waits on the provider."""
  return {
    "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
    "source": str(sources.data_dir / SESSION),
    "training_session": session(sources.data_dir),
    "jobs": jobs(sources.data_dir),
  }


def _json(document: dict[str, object]) -> bytes:
  return json.dumps(document, ensure_ascii=False).encode()


def respond(target: str, sources: Sources) -> tuple[HTTPStatus, str, bytes]:
  """Status, content type and body for a GET of `target` (a path; any query is ignored)."""
  parts = urlsplit(target)
  if parts.path == "/":
    return HTTPStatus.OK, HTML_TYPE, PAGE.encode()
  if parts.path == "/api/status":
    return HTTPStatus.OK, JSON_TYPE, _json(payload())
  if parts.path == "/api/live":
    return HTTPStatus.OK, JSON_TYPE, _json(live_payload(sources))
  return HTTPStatus.NOT_FOUND, JSON_TYPE, _json({"error": "not found"})


class StatusHandler(BaseHTTPRequestHandler):
  """Answer GET /, /api/live and /api/status; a failure becomes a JSON 500, never an exception."""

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
