"""A real local HTTP server standing in for mlx_lm.server or vLLM in the chat's tests."""

import json
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

type Respond = Callable[[dict[str, object]], tuple[str, str]]  # request body -> (type, text)


def streamed(text: str) -> tuple[str, str]:
  """An OpenAI-style event stream of one answer and its usage."""
  events = [
    {"choices": [{"delta": {"content": text}}]},
    {"choices": [], "usage": {"prompt_tokens": 9}},
  ]
  body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
  return "text/event-stream", body


@contextmanager
def local_server(respond: Respond) -> Iterator[str]:
  """Serve /v1/chat/completions with `respond`; any other path (e.g. /tokenize) gets 404, so
  the chat falls back to its token estimate."""

  def post(handler: BaseHTTPRequestHandler) -> None:
    body = json.loads(handler.rfile.read(int(handler.headers["Content-Length"])))
    if handler.path != "/v1/chat/completions":
      handler.send_error(404)
      return
    kind, text = respond(body)
    handler.send_response(200)
    handler.send_header("Content-Type", kind)
    handler.end_headers()
    handler.wfile.write(text.encode())

  def quiet(_: BaseHTTPRequestHandler, *__: object) -> None:
    return

  # http.server calls the fixed hook name do_POST; a type() class keeps it out of a def.
  reply = type("Reply", (BaseHTTPRequestHandler,), {"do_POST": post, "log_message": quiet})
  server = ThreadingHTTPServer(("127.0.0.1", 0), reply)
  threading.Thread(target=server.serve_forever, daemon=True).start()
  try:
    yield f"http://127.0.0.1:{server.server_address[1]}"
  finally:
    server.shutdown()
