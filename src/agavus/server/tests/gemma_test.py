"""Agathe's GPU answers: the excerpts ride on the last turn and the stream becomes chat text."""

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from agavus.model.law_search import Hit
from agavus.model.sft_context import with_context
from agavus.server.gemma import (
  CONTEXT,
  HISTORY,
  MAX_TOKENS,
  SYSTEM,
  Gemma,
  Limits,
  answer,
  chosen,
  counter,
  deltas,
  faults,
  reply_tokens,
  request,
  tokens,
)

LMP = "Lei nº 11.340, de 7 de agosto de 2006"
PROMPT_TOKENS = 2609
REVIEW = Hit("lmp, art. 19", LMP, "19", "Art. 19. As medidas protetivas de urgência poderão…")
TURN_SHOWN = with_context("Como revogar a medida?", [REVIEW])


def _long_chat() -> list[tuple[str, str]]:
  """Three long exchanges: together they fill most of a 7,168-token window."""
  long = "O juiz deferiu a medida e eu quero entender os próximos passos do processo. " * 60
  return [("user" if n % 2 == 0 else "assistant", f"{n} {long}") for n in range(6)]


def _search(question: str, _earlier: object) -> list[Hit]:
  assert question == "Como revogar a medida?"
  return [REVIEW]


def test_the_last_turn_carries_the_excerpts_and_old_turns_are_trimmed() -> None:
  total = HISTORY + 4
  earlier = [("user", f"pergunta {n}") if n % 2 == 0 else ("assistant", "ok") for n in range(total)]
  messages, shown = request([*earlier, ("user", "Como revogar a medida?")], _search)
  assert messages[0] == {"role": "system", "content": SYSTEM} and shown == [REVIEW]
  assert (
    len(messages) == 1 + HISTORY + 1 and messages[1]["content"] == f"pergunta {total - HISTORY}"
  )
  last = messages[-1]["content"]
  assert last.startswith(f"[1] {LMP}, art. 19:\n") and last.endswith("Como revogar a medida?")


def test_a_long_conversation_drops_its_oldest_exchanges_before_any_excerpt() -> None:
  earlier = _long_chat()
  messages, shown = request([*earlier, ("user", "Como revogar a medida?")], _search)
  assert shown == [REVIEW] and tokens(messages) <= CONTEXT - MAX_TOKENS
  kept = messages[1:-1]
  assert 0 < len(kept) < HISTORY and kept[0]["role"] == "user"
  assert kept[-1]["content"].startswith("5 ")  # the newest exchange stays


def test_excerpts_past_the_window_drop_from_the_lowest_ranked() -> None:
  article = "Art. 22. Constatada a prática de violência doméstica, o juiz poderá aplicar medidas. "
  many = [Hit(f"lmp, art. {n}", LMP, str(n), article * 20) for n in range(40)]
  messages, shown = request([("user", "Como revogar a medida?")], lambda *_: many)
  assert tokens(messages) <= CONTEXT - MAX_TOKENS
  assert 0 < len(shown) < len(many) and shown == many[: len(shown)]


def test_the_estimate_counts_when_the_server_cannot() -> None:
  messages = [{"role": "user", "content": "Como revogar a medida?"}]
  assert counter("http://127.0.0.1:9", "agathe")(messages) == tokens(messages)


def test_the_search_reads_the_recent_turns_for_a_follow_up() -> None:
  seen: list[object] = []

  def search(question: str, earlier: object) -> list[Hit]:
    seen.append((question, earlier))
    return []

  turns = [("user", "Meu ex descumpriu a medida."), ("assistant", "…"), ("user", "E agora?")]
  request(turns, search)
  assert seen == [("E agora?", turns[:2])]


def test_stream_events_become_thought_and_text_pieces_and_usage() -> None:
  events = [
    {"choices": [{"delta": {"role": "assistant"}}]},
    {"choices": [{"delta": {"reasoning": "A pessoa pede revisão; "}}]},
    {"choices": [{"delta": {"reasoning_content": "o art. 19 cabe."}}]},
    {"choices": [{"delta": {"content": "Pelo art. 19, "}}]},
    {"choices": [{"delta": {"content": "o juiz pode rever."}}]},
    {"choices": [], "usage": {"prompt_tokens": PROMPT_TOKENS, "completion_tokens": 9}},
  ]
  lines = [f"data: {json.dumps(event)}\n".encode() for event in events]
  usage: dict[str, int] = {}
  pieces = list(deltas([*lines, b"\n", b"data: [DONE]\n"], usage))
  assert pieces == [
    ("thinking", "A pessoa pede revisão; "),
    ("thinking", "o art. 19 cabe."),
    ("text", "Pelo art. 19, "),
    ("text", "o juiz pode rever."),
  ]
  assert usage["prompt_tokens"] == PROMPT_TOKENS


def test_a_larger_window_keeps_the_whole_long_conversation() -> None:
  earlier = _long_chat()
  turns = [*earlier, ("user", "Como revogar a medida?")]
  small, _ = request(turns, _search)
  large, _ = request(turns, _search, limits=Limits(window=32768))
  assert len(small) < len(large) == 1 + len(earlier) + 1


def test_whole_articles_stay_whole_when_the_excerpt_limit_allows() -> None:
  article = Hit("lmp, art. 19", LMP, "19", "Art. 19. " + "As medidas protetivas. " * 80)
  cut, _ = request([("user", "Como revogar a medida?")], lambda *_: [article])
  whole, _ = request(
    [("user", "Como revogar a medida?")], lambda *_: [article], limits=Limits(excerpt=4000)
  )
  assert "…" in cut[-1]["content"] and article.text in whole[-1]["content"]


def test_thinking_gets_a_larger_reply_budget() -> None:
  plain = Gemma("http://x", "agathe", _search)
  assert reply_tokens(plain) == MAX_TOKENS
  assert reply_tokens(Gemma("http://x", "agathe", _search, thinking=True)) > MAX_TOKENS


def test_out_of_scope_questions_go_to_the_base_model() -> None:
  routed = Gemma("http://x", "agathe", _search, "gemma-4-12b-it", lambda text: "pensão" in text)
  assert chosen(routed, [("user", "Posso reduzir a pensão?")]) == "agathe"
  assert chosen(routed, [("user", "Qual o prazo da usucapião?")]) == "gemma-4-12b-it"
  follow_up = [("user", "Meu ex atrasou a pensão."), ("assistant", "…"), ("user", "E o prazo?")]
  assert chosen(routed, follow_up) == "agathe"  # the whole conversation decides, not one turn
  assert chosen(Gemma("http://x", "agathe", _search), [("user", "usucapião")]) == "agathe"


@contextmanager
def _server(replies: list[str]) -> Iterator[str]:
  """A local OpenAI-style server that streams `replies` in turn, like mlx_lm.server."""

  def post(handler: BaseHTTPRequestHandler) -> None:
    handler.rfile.read(int(handler.headers["Content-Length"]))
    if handler.path != "/v1/chat/completions":  # /tokenize: the chat falls back to its estimate
      handler.send_error(404)
      return
    text = replies.pop(0)
    events = [
      {"choices": [{"delta": {"content": text}}]},
      {"choices": [], "usage": {"prompt_tokens": 9}},
    ]
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.end_headers()
    handler.wfile.write(body.encode())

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


def test_an_answer_citing_what_was_not_shown_is_written_again() -> None:
  wrong, right = "Pelo art. 19, § 9º, cabe revisão.", "Pelo art. 19, o juiz pode rever a medida."
  with _server([wrong, right]) as url:
    events = [
      json.loads(raw)
      for raw in answer(Gemma(url, "agathe", _search), [("user", "Como revogar a medida?")])
    ]
  kinds = [next(iter(event)) for event in events]
  assert kinds == ["text", "retry", "text", "metrics"]
  assert events[2]["text"] == right and events[-1]["metrics"]["attempts"] == len([wrong, right])
  assert faults(right, TURN_SHOWN) == [] and faults("  ", TURN_SHOWN) == ["resposta vazia"]
