"""Agathe's written answers for the chat: Gemma 4 with Agathe's adapter, served by vLLM on the
rented GPU behind an OpenAI-compatible endpoint (docs/DESIGN.md §11).

The last user turn carries the excerpts the chat retrieves, in the training format
(`sft_context.with_context`), so the model sees what it was trained on. Agathe may give an
opinion and practical ideas, but cites only those excerpts. The reply streams as the chat's
NDJSON lines: text pieces, then metrics and the excerpts shown as sources.
"""

import json
import re
import urllib.request
from collections.abc import Callable, Generator, Iterable, Iterator, Sequence
from dataclasses import dataclass
from math import ceil
from time import perf_counter

from agavus.model.law_search import Hit
from agavus.model.repair import unsupported
from agavus.model.sft_context import CONTEXT_CHARS, WHOLE, with_context
from agavus.model.thinking import bare_quote
from agavus.server.research import Steps, completions

# The owner's purpose: a firm advocate for whoever is asking, including people facing false
# accusations; she never presumes the other party lies nor helps anyone get around a court order.
SYSTEM = (
  "Você é Agathe, assistente sobre direito de família e Lei Maria da Penha no Brasil. Responda "
  "em português claro e direto. Fique do lado de quem pergunta e dê uma opinião firme: explique "
  "o que os trechos de lei numerados preveem, aplique-os aos fatos e sugira caminhos práticos e "
  "criativos (que provas reunir, o que pedir ao juiz, a quem recorrer). Se a pessoa é acusada, "
  "defenda-a com vigor: presunção de inocência, direito de defesa e ao contraditório, "
  "convivência com os filhos, revisão das medidas e, havendo prova de falsidade, a "
  "responsabilização de quem acusou falsamente. Nunca presuma que a outra parte mente e nunca "
  "ajude a descumprir medida protetiva ou a procurar, pressionar ou intimidar alguém: cumprir a "
  "ordem enquanto a contesta é a defesa mais forte. Cite só artigos desses trechos, nunca de "
  "memória; se eles não bastam, diga isso. Se pedirem sua opinião, dê a sua posição com firmeza "
  "e fundamente-a nos trechos; nunca responda que não tem opinião por ser uma inteligência "
  "artificial. Em risco, indique o 190. Não prometa resultado e "
  "indique a Defensoria Pública ou a advocacia."
)
TEMPERATURE = 0.7  # the owner asked for creative answers; citations stay bound to the excerpts
MAX_TOKENS = 900
THINKING_TOKENS = 2000  # with thinking on, the thought shares the answer's budget
HISTORY = (
  12  # earlier turns kept at most (6 exchanges); `request` drops more when the window is full
)
CONTEXT = (
  7168  # a rented 5090's --max-model-len (teacher.py); the MacBook takes 32,768 (--gemma-context)
)
# The prompt is counted by the server's /tokenize; when that fails, estimated from characters:
# long pt-BR prompts and answers run 2.74-4 characters a token (median 3.5, 2026-12-04), so the
# estimate overcounts by up to ~25% and trims more than needed, never too little.
CHARS_PER_TOKEN = 2.7
MESSAGE_TOKENS = 8  # chat-template tokens around each message
ATTEMPTS = 3  # answers written at most; a failed check streams a `retry` line, then the next
UNAVAILABLE = "O modelo da Agathe não respondeu agora. Tente de novo em instantes."
type Messages = list[dict[str, str]]
type Turns = Sequence[tuple[str, str]]
type Hits = Callable[[str, Turns], Sequence[Hit]]  # (question, earlier turns) -> excerpts
type Count = Callable[[Messages], int]
type Research = Callable[[str, Turns], Steps]  # (question, earlier turns) -> notes, excerpts


@dataclass(frozen=True)
class Gemma:
  """Where Agathe is served and how the chat finds excerpts for a question.

  With `base` and `in_scope`, a question the area router confidently rejects as outside family
  law and domestic violence goes to Gemma 4 alone. Off by default since v2.3, which answers
  general civil law (OAB) better than the base model (2026-12-03, docs/evals.md)."""

  url: str  # e.g. http://127.0.0.1:18864, tunneled to the GPU
  model: str  # served model name: 'agathe' is the adapter, the base names serve Gemma alone
  hits: Hits
  base: str | None = None  # the served base model for out-of-scope questions
  in_scope: Callable[[str], bool] | None = None  # the area router: False only when rejected
  thinking: bool = False  # Gemma 4's thinking mode: a separate thought precedes the answer
  context: int = CONTEXT  # the server's window in tokens: prompt and reply together
  excerpt: int = CONTEXT_CHARS  # characters each excerpt keeps (whole articles on the MacBook)
  research: Research | None = None  # Gemma 4 alone calls tools first (server/research.py)


@dataclass(frozen=True)
class Limits:
  """What one request may use: the server's window, the reply's share, each excerpt's length."""

  window: int = CONTEXT
  reply: int = MAX_TOKENS
  excerpt: int = CONTEXT_CHARS


def reply_tokens(gemma: Gemma) -> int:
  """The window left for the reply: the answer, plus its thought when thinking is on."""
  return THINKING_TOKENS if gemma.thinking else MAX_TOKENS


def chosen(gemma: Gemma, turns: Sequence[tuple[str, str]]) -> str:
  """The served model for this conversation: Agathe unless the router rejects its subject."""
  if gemma.base is None or gemma.in_scope is None:
    return gemma.model
  asked = " ".join(text for role, text in turns if role == "user")
  return gemma.model if gemma.in_scope(asked) else gemma.base


def tokens(messages: Messages) -> int:
  """At least the prompt tokens of these messages (see CHARS_PER_TOKEN)."""
  return sum(MESSAGE_TOKENS + ceil(len(m["content"]) / CHARS_PER_TOKEN) for m in messages)


def counter(url: str, model: str) -> Count:
  """The served model's exact prompt tokens (vLLM /tokenize), else the estimate (`tokens`)."""

  def count(messages: Messages) -> int:
    body = {"model": model, "messages": messages, "add_generation_prompt": True}
    call = urllib.request.Request(
      f"{url}/tokenize", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    try:
      with urllib.request.urlopen(call, timeout=10) as reply:
        return int(json.load(reply)["count"])
    except (OSError, ValueError, KeyError, TypeError):
      return tokens(messages)

  return count


def request(
  turns: Turns, hits: Hits, count: Count = tokens, limits: Limits = Limits()
) -> tuple[Messages, list[Hit]]:
  """Chat-completion messages (system, recent history, excerpts + question) and the excerpts.

  The prompt leaves `limits.reply` tokens of the window for the answer: the oldest exchanges go
  first, as the excerpts belong to the question asked now, then the lowest-ranked excerpts."""
  *earlier, (_, question) = turns
  recent = earlier[-HISTORY:]
  found = list(hits(question, recent))
  history = [{"role": role, "content": text} for role, text in recent]

  def messages() -> Messages:
    last = {"role": "user", "content": with_context(question, found, limits.excerpt)}
    return [{"role": "system", "content": SYSTEM}, *history, last]

  while count(messages()) > limits.window - limits.reply and (history or found):
    if history:
      history = history[2:]  # one user + assistant exchange, so the roles still alternate
    else:
      found.pop()
  return messages(), found


def deltas(lines: Iterable[bytes], usage: dict[str, int]) -> Iterator[tuple[str, str]]:
  """("text" | "thinking", piece) from an OpenAI-compatible event stream; token usage lands in
  `usage`. The thought arrives as `reasoning` (mlx_lm, newer vLLM) or `reasoning_content`."""
  for raw in lines:
    line = raw.decode("utf-8").strip()
    if not line.startswith("data: ") or line == "data: [DONE]":
      continue
    event = json.loads(line.removeprefix("data: "))
    if isinstance(event.get("usage"), dict):
      usage.update(event["usage"])
    choices = event.get("choices") or []
    delta = choices[0].get("delta", {}) if choices else {}
    thought = delta.get("reasoning") or delta.get("reasoning_content")
    if isinstance(thought, str) and thought:
      yield "thinking", thought
    piece = delta.get("content")
    if isinstance(piece, str) and piece:
      yield "text", piece


def line(value: dict[str, object]) -> bytes:
  """One NDJSON line of the chat stream."""
  return (json.dumps(value, ensure_ascii=False) + "\n").encode()


def _streamed(
  url: str, body: dict[str, object], usage: dict[str, int]
) -> Iterator[tuple[str, str]]:
  """One attempt's ("text" | "thinking", piece) pieces; raises OSError or ValueError when the
  server does not answer."""
  with urllib.request.urlopen(completions(url, body), timeout=180) as stream:
    yield from deltas(stream, usage)


QUESTION_BACK = 240  # characters: a reply this short ending in '?' asks instead of answering


def faults(text: str, turn: str) -> list[str]:
  """Why an answer must be written again: empty; only a question back ('Você quer saber…?', 3
  of 8 canary answers of v2.6 with thinking on); only the transcribed article ('Art. 2º …
  Fonte: …'); or citing a part of an article the excerpts in `turn` do not show
  (`repair.unsupported`, the check that screened v2.5 and v2.6's data)."""
  answer = text.strip()
  if not answer:
    return ["resposta vazia"]
  if len(answer) <= QUESTION_BACK and answer.endswith("?"):
    return ["perguntou em vez de responder"]
  if bare_quote(answer):
    return ["só transcreveu o artigo"]
  # An article the excerpts themselves mention ('nos termos do art. 1.584') is shown by name:
  # citing it is not inventing it (the v2.6 chat rewrote such answers three times, 2026-12-05).
  mentioned = turn.lower()
  wrong = [cited for cited in unsupported(text, turn) if cited.lower() not in mentioned]
  return [f"citou trecho não mostrado: {cited}" for cited in wrong]


def cited_in(answer: str, hits: Sequence[Hit]) -> list[bool]:
  """Which shown excerpts the answer cites: by its number ('[3]'), its article ('art. 19',
  'art. 5º') or, for a precedent or a page, its name or a long number in it ('REsp 1775341')."""
  text = answer.lower()
  found = []
  for index, hit in enumerate(hits, 1):
    number = hit.number.replace("º", "").replace("°", "").lower()
    article = number not in {"", WHOLE} and re.search(
      rf"\bart(?:igo)?s?\.?\s*{re.escape(number)}(?:º|°|o)?(?![\d.])", text
    )
    named = number == WHOLE and (
      hit.name.lower() in text or any(n in text for n in re.findall(r"\d{4,}", hit.name))
    )
    found.append(f"[{index}]" in text or bool(article) or bool(named))
  return found


def rewrite(messages: Messages, sent: str, found: Sequence[str]) -> Messages:
  """The next attempt's messages: the failed answer and what to fix, so it is not repeated."""
  note = (
    "Reescreva a resposta corrigindo isto: " + "; ".join(found[:3]) + ". Cite só artigos dos "
    "trechos numerados, explique em vez de transcrever e responda sem devolver a pergunta."
  )
  return [*messages, {"role": "assistant", "content": sent}, {"role": "user", "content": note}]


def _researched(gemma: Gemma, turns: Turns) -> Generator[bytes, None, list[Hit]]:
  """The research step's notes as thought lines, then the excerpts it found (none without)."""
  if gemma.research is None:
    return []
  *earlier, (_, question) = turns
  steps = gemma.research(question, earlier)
  while True:
    try:
      note = next(steps)
    except StopIteration as done:
      return list(done.value)
    yield line({"thinking": note})


def first(found: Sequence[Hit], hits: Hits) -> Hits:
  """The research's excerpts first, then the search's, each article once."""
  seen = {hit.origin_ref for hit in found}

  def merged(question: str, earlier: Turns) -> list[Hit]:
    return [*found, *(hit for hit in hits(question, earlier) if hit.origin_ref not in seen)]

  return merged if found else hits


def speeds(usage: dict[str, int], asked: float, first: float, done: float) -> dict[str, float]:
  """The last attempt's tokens and speeds: the prompt read until the first piece arrived, the
  reply (thought included) written from then on."""
  read, written = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
  return {
    "input_tokens": read,
    "output_tokens": written,
    "input_per_second": read / (first - asked) if first > asked else 0.0,
    "output_per_second": written / (done - first) if done > first else 0.0,
  }


def answer(gemma: Gemma, turns: Sequence[tuple[str, str]]) -> Iterator[bytes]:
  """Stream Agathe's reply to the last user turn, then metrics and the excerpts shown.

  An attempt whose answer fails `faults` is replaced: the chat gets a `retry` line with the
  reason and the next attempt streams in its place, up to ATTEMPTS; the last one stands."""
  began = perf_counter()
  model = chosen(gemma, turns)
  researched = yield from _researched(gemma, turns)
  research_seconds = perf_counter() - began
  reply = reply_tokens(gemma)
  limits = Limits(gemma.context, reply, gemma.excerpt)
  hits = first(researched, gemma.hits)
  messages, found = request(turns, hits, counter(gemma.url, model), limits)
  body = {
    "model": model,
    "messages": messages,
    "stream": True,
    "stream_options": {"include_usage": True},
    "temperature": TEMPERATURE,
    "max_tokens": reply,
    "chat_template_kwargs": {"enable_thinking": gemma.thinking},
  }
  sent, usage, attempt = "", dict[str, int](), 0
  asked = opened = perf_counter()
  for attempt in range(1, ATTEMPTS + 1):
    sent, asked, opened = "", perf_counter(), 0.0
    try:
      for kind, piece in _streamed(gemma.url, body, usage):
        opened = opened or perf_counter()
        sent += piece if kind == "text" else ""
        yield line({kind: piece})
    except (OSError, ValueError):
      yield line({"text": UNAVAILABLE})
      break
    found_faults = faults(sent, messages[-1]["content"])
    if not found_faults or attempt == ATTEMPTS:
      break
    yield line({"retry": "Refazendo: " + "; ".join(found_faults[:3])})
    body["messages"] = rewrite(messages, sent, found_faults)
    if found_faults == ["resposta vazia"]:  # the thought used the turn: answer directly
      body["chat_template_kwargs"] = {"enable_thinking": False}
  metrics = {
    "seconds": perf_counter() - began,
    "characters": len(sent),
    "used": usage.get("prompt_tokens", 0),
    "capacity": gemma.context,
    "generated": True,
    "model": model,
    "attempts": attempt,
    "researched": len(researched),
    "research_seconds": research_seconds,
    **speeds(usage, asked, opened, perf_counter()),
  }
  sources = [
    {"name": h.name, "number": h.number, "origin_ref": h.origin_ref, "cited": cited}
    for h, cited in zip(found, cited_in(sent, found), strict=True)
  ]
  yield line({"metrics": metrics, "sources": sources})
