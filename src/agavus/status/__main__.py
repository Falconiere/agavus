"""Serve the Agathe status dashboard with python -m agavus.status."""

import argparse
import sys
from collections.abc import Sequence
from contextlib import suppress
from functools import partial
from http.server import ThreadingHTTPServer

from agavus.config.settings import load_settings
from agavus.status.api import StatusHandler, sources_from

LOOPBACK = "127.0.0.1"


def serve(arguments: Sequence[str]) -> int:
  """Serve the dashboard page and its JSON on the loopback interface only."""
  parser = argparse.ArgumentParser(prog="python -m agavus.status")
  parser.add_argument("--port", type=int, default=7863, help="local port (default: 7863)")
  port: int = parser.parse_args(arguments).port
  handler = partial(StatusHandler, sources=sources_from(load_settings()))
  with ThreadingHTTPServer((LOOPBACK, port), handler) as httpd:
    print(f"Agathe status · http://{LOOPBACK}:{httpd.server_port}", flush=True)
    with suppress(KeyboardInterrupt):
      httpd.serve_forever()
  return 0


if __name__ == "__main__":
  raise SystemExit(serve(sys.argv[1:]))
