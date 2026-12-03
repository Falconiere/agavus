"""Loopback CPU inference API for the local chat. Conversations stay in the browser."""

import json
import re
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from time import perf_counter
from typing import Protocol, runtime_checkable
from urllib.parse import unquote
from wsgiref.types import StartResponse, WSGIApplication, WSGIEnvironment

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from agavus.answer.compose import Answer
from agavus.corpus.statutes import STATUTES
from agavus.model.agathe import AgatheModel, framed
from agavus.model.generation import Tally, pieces
from agavus.model.law_search import Hit
from agavus.model.passages import Extractor
from agavus.model.report import SAMPLE_CHARS
from agavus.model.sft import ROLES, prompt, render_turns
from agavus.model.sft_context import NOT_FOUND
from agavus.model.tokenizer import encode
from agavus.retrieve.research import PUBLIC, Passage
from agavus.server.gemma import Gemma
from agavus.server.gemma import answer as gemma_answer
from agavus.server.gemma import line as _line

STREAM_HEADERS = [("Content-Type", "application/x-ndjson"), ("Cache-Control", "no-store")]
MAX_BODY = 1024 * 1024
MAX_DOCUMENT_BODY = 16 * 1024 * 1024
MAX_DOCUMENT_TOKENS = 1_000_000
MAX_DOCUMENT_EXCERPT = 1200
MIN_TERM_LENGTH = 3
MIN_MATCH_TERMS = 2
FLUENCY_CHARS = 240
FLUENCY_PROMPTS = {
  "greeting": ("Cumprimento", "Olá! Que bom falar com você. "),
  "simple-wording": (
    "Em palavras simples",
    "Em palavras simples: a reunião foi adiada para amanhã. ",
  ),
  "time-correction": ("Correção de horário", "Correção: agora são três horas da tarde. "),
  "daily-plan": ("Plano cotidiano", "Para organizar o dia, eu começo fazendo uma lista curta: "),
}
NO_EXTRACTOR = (
  "Um checkpoint de chat só responde citando trechos de lei. Instale o índice "
  "(python -m agavus.model build-search) e o reranker (python -m agavus.model fetch-reranker)."
)
LOOPED = "\n\n[Resposta interrompida: o modelo entrou em repetição. Confira os textos citados.]"
FLUENCY_LOOPED = "\n\n[Texto interrompido: o modelo entrou em repetição.]"
HELP = (
  "Posso buscar trechos oficiais citados sobre direito de família e violência doméstica, "
  "inclusive a Lei Maria da Penha. Não dou aconselhamento jurídico; quando não houver um "
  "trecho que responda à pergunta, aviso que não encontrei base suficiente."
)
HELP_REQUEST = re.compile(
  r"(?:como (?:voc[eê] )?pode me ajudar|(?:em que|no que) (?:voc[eê] )?(?:pode )?(?:me )?ajuda[r]?|"
  r"o que (?:voc[eê]|vc) (?:sabe(?: fazer)?|faz|consegue fazer|pode fazer))[?!. ]*",
  re.I,
)
WORDS = re.compile(r"[\wÀ-ÖØ-öø-ÿ]+")
COMMON_DOCUMENT_TERMS = frozenset(
  {"agora", "ainda", "como", "com", "essa", "esse", "esta", "este", "para", "que", "uma", "você"}
)


Research = Callable[[str], list[Passage]]
ACERVO = re.compile(r"^pesquisar no acervo\s*:\s*(.+)$", re.I | re.S)


class Answerer(Protocol):
  """The product's area-aware cited-answer path, used by opt-in local chat."""

  def answer(self, question: str) -> Answer:
    """Return a verified answer or an honest defer/reject."""


@runtime_checkable
class ResearchAnswerer(Answerer, Protocol):
  """A local answer service with an attributed research collection."""

  def research(self, question: str) -> list[Passage]:
    """Return the public research results for a search query."""


@dataclass(frozen=True)
class ChatService:
  """Dependencies of the chat continuation route."""

  model: AgatheModel
  chat: bool
  extractor: Extractor | None
  answerer: Answerer | None
  research: Research | None
  gemma: Gemma | None = None


def _closing(
  model: AgatheModel,
  prefix: str,
  sources: Sequence[dict[str, str]],
  shown: str,
  extra: dict[str, object],
) -> bytes:
  """The last line: inference metrics with initial context use in tokens, and the sources."""
  capacity = model.config.context
  used = min(len(framed(model.tokenizer, prefix)) - 1, capacity)
  metrics = {"characters": len(shown), "used": used, "capacity": capacity} | extra
  return _line({"metrics": metrics, "sources": list(sources)})


def _hit_source(hit: Hit) -> dict[str, str]:
  """The single Planalto source whose verbatim passage was shown."""
  return {"name": hit.name, "number": hit.number, "origin_ref": hit.origin_ref}


def _answer_source(ref: str) -> dict[str, str]:
  """A product citation without inventing a Planalto URL or article number."""
  law = ref.partition(", art. ")[0]
  url = next((row.url for row in STATUTES if row.name == law), None)
  result = {"name": ref, "number": "", "origin_ref": ref, "label": ref}
  return result if url is None else result | {"url": url}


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


def fluency_answer(model: AgatheModel, prompt_id: str) -> Iterator[bytes]:
  """Greedily complete one fixed neutral prompt, never an arbitrary chat message."""
  prompt_text = FLUENCY_PROMPTS[prompt_id][1]
  tally = Tally()
  sent = ""
  for piece in pieces(model, prompt_text, FLUENCY_CHARS, True, tally):
    sent += piece
    yield _line({"text": piece})
  if tally.looped:
    yield _line({"text": FLUENCY_LOOPED})
  extra = {
    "seconds": tally.seconds,
    "looped": tally.looped,
    "fluency": True,
    "generated": True,
    "greedy": True,
    "prompt_id": prompt_id,
  }
  yield _closing(model, prompt_text, (), sent, extra)


def extractive_answer(
  model: AgatheModel,
  prefix: str,
  extractor: Extractor | None,
  question: str,
  answerer: Answerer | None = None,
) -> Iterator[bytes]:
  """The best passage of the articles found, verbatim with its source, or NOT_FOUND.

  Metrics add the reranker `score` of the chosen passage; the articles consulted follow.
  """
  began = perf_counter()
  choice, answered, sources = None, False, []
  if HELP_REQUEST.fullmatch(question.strip()):
    shown = HELP
  else:
    shown = NOT_FOUND
    if extractor is not None:
      shown, _, choice = extractor.answer(question)
    if answerer is not None and (choice is None or not choice.lookup):
      answer = answerer.answer(question)
      shown, choice, answered = answer.text, None, True
      sources = [_answer_source(ref) for ref in answer.sources]
    elif choice is not None and shown != NOT_FOUND:
      sources = [_hit_source(choice.passage.hit)]
      if choice.example:
        sources.append(_hit_source(choice.example.hit))
    elif extractor is None:
      raise ValueError(NO_EXTRACTOR)
  extra: dict[str, object] = {"seconds": perf_counter() - began, "extractive": True}
  extra |= {"used": 0, "generated": False}
  extra |= {"score": None if choice is None else round(choice.score, 3)}
  if shown == HELP:
    extra["help"] = True
  if answered:
    extra["answerer"] = True
  yield _line({"text": shown})
  yield _closing(model, prefix, sources, shown, extra)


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


def _last_question(messages: object) -> str:
  """Return the validated final user text from a chat request."""
  if not isinstance(messages, list) or not messages:
    raise ValueError
  last = messages[-1]
  if not isinstance(last, dict) or last.get("role") != "user":
    raise ValueError
  text = last.get("text")
  if not isinstance(text, str):
    raise ValueError
  return text


def _paragraphs(document: str) -> Iterator[tuple[int, str]]:
  """Yield nonempty blank-line paragraphs with stable one-based references."""
  for number, paragraph in enumerate(re.split(r"\n[ \t]*\n", document), start=1):
    if paragraph.strip():
      yield number, paragraph.strip()


def _terms(text: str) -> tuple[str, ...]:
  """Normalized words used for exact phrase matching only."""
  return tuple(word.casefold() for word in WORDS.findall(text))


def _phrases(question: str) -> Iterator[tuple[str, ...]]:
  """Yield exact question phrases with at least two nontrivial terms, longest first."""
  query = _terms(question)
  for size in range(min(6, len(query)), 1, -1):
    for start in range(len(query) - size + 1):
      phrase = query[start : start + size]
      meaningful = [word for word in phrase if len(word) >= MIN_TERM_LENGTH]
      if len(meaningful) >= MIN_MATCH_TERMS and not set(meaningful).issubset(COMMON_DOCUMENT_TERMS):
        yield phrase


def _matched_phrase(paragraph: str, question: str) -> tuple[str, ...] | None:
  """The strongest literal normalized question phrase in a paragraph, if present."""
  paragraph_words = f" {' '.join(_terms(paragraph))} "
  for phrase in _phrases(question):
    if f" {' '.join(phrase)} " in paragraph_words:
      return phrase
  return None


def _excerpt(paragraph: str, phrase: tuple[str, ...]) -> str | None:
  """Bound a verbatim window around the exact phrase retained for display."""
  pattern = r"(?<!\w)" + r"\W+".join(map(re.escape, phrase)) + r"(?!\w)"
  match = re.search(pattern, paragraph, flags=re.IGNORECASE)
  if match is None:
    return None
  room = MAX_DOCUMENT_EXCERPT - 2
  start = max(0, min(match.start() - room // 2, len(paragraph) - room))
  end = min(len(paragraph), start + room)
  left, right = ("…" if start else ""), ("…" if end < len(paragraph) else "")
  return f"{left}{paragraph[start:end]}{right}"


def document_answer(
  model: AgatheModel, document: str | Sequence[str], question: str
) -> tuple[str, list[dict[str, str]], dict[str, object]]:
  """Quote one uploaded-document paragraph with its local reference, or defer.

  A sequence is a PDF's page texts; its citation adds the one-based page.
  """
  pages = [document] if isinstance(document, str) else list(document)
  tokens = sum(len(encode(model.tokenizer, page)) for page in pages)
  if tokens > MAX_DOCUMENT_TOKENS:
    raise ValueError("O documento excede 1.000.000 tokens do modelo.")
  began = perf_counter()
  choice: tuple[int, int, str, tuple[str, ...]] | None = None
  for page_number, page in enumerate(pages, start=1):
    for number, paragraph in _paragraphs(page):
      phrase = _matched_phrase(paragraph, question)
      if phrase is not None and (choice is None or len(phrase) > len(choice[3])):
        choice = page_number, number, paragraph, phrase
  metrics: dict[str, object] = {
    "characters": 0,
    "seconds": perf_counter() - began,
    "document": True,
    "document_tokens": tokens,
    "used": 0,
    "capacity": model.config.context,
  }
  if choice is None:
    metrics["characters"] = len(NOT_FOUND)
    return NOT_FOUND, [], metrics
  page_number, number, paragraph, phrase = choice
  excerpt = _excerpt(paragraph, phrase)
  if excerpt is None:
    metrics["characters"] = len(NOT_FOUND)
    return NOT_FOUND, [], metrics
  source = {"name": "Documento enviado", "number": str(number), "origin_ref": f"document:{number}"}
  where = f"parágrafo {number}"
  if not isinstance(document, str):
    where = f"página {page_number}, {where}"
    source |= {"page": str(page_number), "origin_ref": f"document:{page_number}:{number}"}
  shown = f"{excerpt}\n\nFonte: documento, {where}."
  metrics["characters"] = len(shown)
  return shown, [source], metrics


def _media_type(env: WSGIEnvironment) -> str:
  """The request media type without parameters."""
  return str(env.get("CONTENT_TYPE", "")).partition(";")[0].strip().lower()


def _raw_body(env: WSGIEnvironment, maximum: int) -> bytes:
  """Read one nonempty request body of at most `maximum` bytes."""
  length = int(env.get("CONTENT_LENGTH") or 0)
  if not 0 < length <= maximum:
    raise ValueError
  return bytes(env["wsgi.input"].read(length))


def _body(env: WSGIEnvironment, maximum: int) -> dict[str, object]:
  """Read one bounded JSON object from a WSGI request."""
  if _media_type(env) != "application/json":
    raise ValueError
  body = json.loads(_raw_body(env, maximum))
  if not isinstance(body, dict):
    raise ValueError
  return body


def _pdf_pages(data: bytes) -> list[str]:
  """Extract each page's text from an uploaded PDF; unreadable files raise ValueError."""
  try:
    return [page.extract_text() for page in PdfReader(BytesIO(data)).pages]
  except PyPdfError as error:
    raise ValueError("PDF ilegível") from error


def _document_response(model: AgatheModel, env: WSGIEnvironment) -> Iterable[bytes]:
  """Serialize a document-only retrieval result as the normal NDJSON response.

  A JSON body carries `document` and `question`; a PDF body takes the question from the
  percent-encoded X-Agathe-Question header, since non-ASCII header bytes are not portable.
  """
  document: object
  if _media_type(env) == "application/pdf":
    question: object = unquote(str(env.get("HTTP_X_AGATHE_QUESTION", "")))
    document = _pdf_pages(_raw_body(env, MAX_DOCUMENT_BODY))
  else:
    body = _body(env, MAX_DOCUMENT_BODY)
    document, question = body["document"], body["question"]
    if not isinstance(document, str):
      raise ValueError
  if not isinstance(question, str) or not document or not question.strip():
    raise ValueError
  shown, sources, metrics = document_answer(model, document, question)
  return [_line({"text": shown}), _line({"metrics": metrics, "sources": sources})]


def _special_route(
  env: WSGIEnvironment, respond: StartResponse, headers: list[tuple[str, str]], model: AgatheModel
) -> Iterable[bytes]:
  """Serve the two scoped tools with the body limit and validation for each."""
  document = env["PATH_INFO"] == "/api/document"
  try:
    if document:
      response = _document_response(model, env)
    else:
      body = _body(env, MAX_BODY)
      prompt_id = body.get("prompt_id")
      if (
        set(body) != {"prompt_id"}
        or not isinstance(prompt_id, str)
        or prompt_id not in FLUENCY_PROMPTS
      ):
        raise ValueError
      response = fluency_answer(model, prompt_id)
  except (ValueError, TypeError, KeyError):
    respond("400 Bad Request", headers)
    message = (
      "Envie um PDF ou documento e pergunta em JSON até 1.000.000 tokens."
      if document
      else "Escolha um teste de português disponível."
    )
    return [_line({"error": message})]
  respond("200 OK", STREAM_HEADERS)
  return response


def _research_response(model: AgatheModel, lookup: Research, question: str) -> Iterable[bytes]:
  """Show attributed search results without sending evidence to the generator."""
  began = perf_counter()
  hits = [p for p in lookup(question) if p.kind in PUBLIC]
  sources = []
  for p in hits:
    ref = p.origin.partition(" · ")[0]
    item = _answer_source(ref)
    if ref.startswith(("http://", "https://")):
      item["url"] = ref.partition(", art. ")[0]
    kind = "Legislação" if p.kind == "statute" else "Publicação"
    sources.append(item | {"origin_ref": p.origin, "label": f"{kind} · {p.origin} · {p.credit}"})
  shown = "\n\n".join(f"[{i}] {p.text}" for i, p in enumerate(hits, 1)) or NOT_FOUND
  metrics = {
    "research": True,
    "generated": False,
    "characters": len(shown),
    "used": 0,
    "capacity": model.config.context,
    "seconds": perf_counter() - began,
  }
  return [_line({"text": shown}), _line({"metrics": metrics, "sources": sources})]


def _continue_route(
  env: WSGIEnvironment,
  respond: StartResponse,
  headers: list[tuple[str, str]],
  service: ChatService,
) -> Iterable[bytes]:
  """Validate one generation request, keeping chat in its cited-answer path."""
  try:
    body = _body(env, MAX_BODY)
    messages = body.get("messages")
    prefix = chat_prefix(messages) if service.chat else body["prefix"]
    question = _last_question(messages) if service.chat else ""
    if not isinstance(prefix, str):
      raise ValueError
  except (ValueError, TypeError, KeyError):
    respond("400 Bad Request", headers)
    wanted = "as mensagens da conversa" if service.chat else "um prefixo de texto"
    return [_line({"error": f"Envie {wanted} em JSON."})]
  respond("200 OK", STREAM_HEADERS)
  if service.chat:
    request = ACERVO.fullmatch(question.strip())
    if service.research is not None and request:
      return _research_response(service.model, service.research, request[1].strip())
    if service.gemma is not None:
      assert isinstance(messages, list)  # chat_prefix validated every turn
      turns = [(str(m["role"]), str(m["text"])) for m in messages]
      return gemma_answer(service.gemma, turns)
    return extractive_answer(service.model, prefix, service.extractor, question, service.answerer)
  return continuation(service.model, prefix)


def application(
  model: AgatheModel,
  name: str,
  *,
  chat: bool = False,
  extractor: Extractor | None = None,
  answerer: Answerer | Gemma | None = None,
) -> WSGIApplication:
  """Serve checkpoint metadata and newline-delimited replies from the same model.

  A chat-tuned run (`chat`) takes {"messages": [...]}. With `answerer` set to a `Gemma`,
  Agathe on the GPU writes the answer from the retrieved excerpts (`server.gemma`); otherwise
  it quotes the best passage the `extractor` finds or the cited answerer's text, and without
  either it raises ValueError. Other runs take {"prefix": "..."} and sample a continuation.
  """
  gemma = answerer if isinstance(answerer, Gemma) else None
  cited = None if isinstance(answerer, Gemma) else answerer
  if chat and extractor is None and answerer is None:
    raise ValueError(NO_EXTRACTOR)
  assets = Path(__file__).with_name("static")
  if not assets.is_dir():
    assets = Path(__file__).resolve().parents[3] / "chat"
  files = {
    "/": (assets / "index.html", "text/html"),
    "/chat.js": (assets / "chat.js", "text/javascript"),
    "/fluency.js": (assets / "fluency.js", "text/javascript"),
    "/chat.css": (assets / "chat.css", "text/css"),
  }
  research = cited.research if isinstance(cited, ResearchAnswerer) else None
  info = _line(
    {
      "name": name if gemma is None else f"Gemma 4 12B · {gemma.model}",
      "parameters": model.size() if gemma is None else None,
      "context": model.config.context,
      "chat": chat,
      "research": chat and research is not None,
      "document_context": "ephemeral-retrieval",
      "fluency_prompts": [
        {"id": prompt_id, "label": prompt[0]} for prompt_id, prompt in FLUENCY_PROMPTS.items()
      ],
    }
  )
  service = ChatService(model, chat, extractor, cited, research, gemma)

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
    if method == "POST" and path in {"/api/document", "/api/fluency"}:
      return _special_route(env, respond, headers, model)
    if route == ("POST", "/api/continue"):
      return _continue_route(env, respond, headers, service)
    respond("404 Not Found", headers)
    return [_line({"error": "Rota desconhecida."})]

  return handle
