"""Loopback CPU inference API for the local chat. Conversations stay in the browser."""

import json
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from time import perf_counter
from wsgiref.types import StartResponse, WSGIApplication, WSGIEnvironment

from agavus.model.agathe import AgatheModel, framed
from agavus.model.generation import Tally, pieces
from agavus.model.law_search import Hit
from agavus.model.passages import Extractor
from agavus.model.report import SAMPLE_CHARS
from agavus.model.sft import ROLES, prompt, render_turns

MAX_BODY = 1024 * 1024
NO_EXTRACTOR = (
  "Um checkpoint de chat só responde citando trechos de lei. Instale o índice "
  "(python -m agavus.model build-search) e o reranker (python -m agavus.model fetch-reranker)."
)
LOOPED = "\n\n[Resposta interrompida: o modelo entrou em repetição. Confira os textos citados.]"


def _line(value: dict[str, object]) -> bytes:
  return (json.dumps(value, ensure_ascii=False) + "\n").encode()


def _closing(
  model: AgatheModel, prefix: str, sources: Sequence[Hit], shown: str, extra: dict[str, object]
) -> bytes:
  """The last line: inference metrics with initial context use in tokens, and the sources."""
  capacity = model.config.context
  used = min(len(framed(model.tokenizer, prefix)) - 1, capacity)
  metrics = {"characters": len(shown), "used": used, "capacity": capacity} | extra
  cited = [
    {"name": hit.name, "number": hit.number, "origin_ref": hit.origin_ref} for hit in sources
  ]
  return _line({"metrics": metrics, "sources": cited})


def continuation(model: AgatheModel, prefix: str) -> Iterator[bytes]:
  """Stream sampled text, then inference metrics including initial context usage in tokens.

  A loop of repeated tokens ends the text with the LOOPED notice.
  """
  tally = Tally()
  sent = ""
  for piece in pieces(model, prefix, SAMPLE_CHARS, False, tally):
    sent += piece
    yield _line({"text": piece})
  if tally.looped:
    yield _line({"text": LOOPED})
  yield _closing(model, prefix, (), sent, {"seconds": tally.seconds, "looped": tally.looped})


def extractive_answer(
  model: AgatheModel, prefix: str, extractor: Extractor, question: str
) -> Iterator[bytes]:
  """The best passage of the articles found, verbatim with its source, or NOT_FOUND.

  Metrics add the reranker `score` of the chosen passage; the articles consulted follow.
  """
  began = perf_counter()
  shown, hits, choice = extractor.answer(question)
  extra: dict[str, object] = {"seconds": perf_counter() - began, "extractive": True}
  extra |= {"score": None if choice is None else round(choice.score, 3)}
  yield _line({"text": shown})
  yield _closing(model, prefix, hits, shown, extra)


def chat_prefix(messages: object) -> str:
  """Earlier turns in turn format, then the last user message as a prompt.

  Raises ValueError unless `messages` is a non-empty list of {"role", "text"} objects
  ending with the user's.
  """
  if not isinstance(messages, list) or not messages:
    raise ValueError("messages must be a non-empty list")
  turns = [(message["role"], message["text"]) for message in messages]
  if any(role not in ROLES or not isinstance(text, str) for role, text in turns):
    raise ValueError("each message needs a known role and a text")
  *earlier, (role, text) = turns
  if role != "user":
    raise ValueError("the last message must be the user's")
  return render_turns(earlier) + prompt(text)


def application(
  model: AgatheModel, name: str, *, chat: bool = False, extractor: Extractor | None = None
) -> WSGIApplication:
  """Serve checkpoint metadata and newline-delimited replies from the same model.

  A chat-tuned run (`chat`) takes {"messages": [...]} and only quotes the best passage the
  `extractor` finds for the last question, so it never shows generated answers; without one
  it raises ValueError. Other runs take {"prefix": "..."} and sample a continuation.
  """
  if chat and extractor is None:
    raise ValueError(NO_EXTRACTOR)
  assets = Path(__file__).with_name("static")
  if not assets.is_dir():
    assets = Path(__file__).resolve().parents[3] / "chat"
  files = {
    "/": (assets / "index.html", "text/html"),
    "/chat.js": (assets / "chat.js", "text/javascript"),
    "/chat.css": (assets / "chat.css", "text/css"),
  }
  info = _line(
    {"name": name, "parameters": model.size(), "context": model.config.context, "chat": chat}
  )

  def handle(env: WSGIEnvironment, respond: StartResponse) -> Iterable[bytes]:
    headers = [("Content-Type", "application/json"), ("Cache-Control", "no-store")]
    route = (env["REQUEST_METHOD"], env["PATH_INFO"])
    method, path = route
    if method == "GET" and path in files:
      file, kind = files[path]
      respond("200 OK", [("Content-Type", f"{kind}; charset=utf-8")])
      return [file.read_bytes()]
    if route == ("GET", "/api/model"):
      respond("200 OK", headers)
      return [info]
    if route != ("POST", "/api/continue"):
      respond("404 Not Found", headers)
      return [_line({"error": "Rota desconhecida."})]
    try:
      length = int(env.get("CONTENT_LENGTH") or 0)
      media_type = env.get("CONTENT_TYPE", "").partition(";")[0].strip().lower()
      if not 0 < length <= MAX_BODY or media_type != "application/json":
        raise ValueError
      body = json.loads(env["wsgi.input"].read(length))
      prefix = chat_prefix(body["messages"]) if chat else body["prefix"]
      if not isinstance(prefix, str):
        raise ValueError
    except (ValueError, TypeError, KeyError):
      respond("400 Bad Request", headers)
      wanted = "as mensagens da conversa" if chat else "um prefixo de texto"
      return [_line({"error": f"Envie {wanted} em JSON."})]
    respond("200 OK", [("Content-Type", "application/x-ndjson"), ("Cache-Control", "no-store")])
    if chat and extractor is not None:
      return extractive_answer(model, prefix, extractor, body["messages"][-1]["text"])
    return continuation(model, prefix)

  return handle
