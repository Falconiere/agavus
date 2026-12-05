"""Agathe's GPU answers: the excerpts ride on the last turn and the stream becomes chat text."""

import json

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
  cited_in,
  counter,
  deltas,
  faults,
  reply_tokens,
  request,
  rewrite,
  speeds,
  tokens,
)
from agavus.server.tests.local import local_server, streamed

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


def test_an_answer_citing_what_was_not_shown_is_written_again() -> None:
  wrong, right = "Pelo art. 19, § 9º, cabe revisão.", "Pelo art. 19, o juiz pode rever a medida."
  replies = [wrong, right]
  with local_server(lambda _: streamed(replies.pop(0))) as url:
    events = [
      json.loads(raw)
      for raw in answer(Gemma(url, "agathe", _search), [("user", "Como revogar a medida?")])
    ]
  kinds = [next(iter(event)) for event in events]
  assert kinds == ["text", "retry", "text", "metrics"]
  assert events[2]["text"] == right and events[-1]["metrics"]["attempts"] == len((wrong, right))
  assert faults(right, TURN_SHOWN) == [] and faults("  ", TURN_SHOWN) == ["resposta vazia"]
  asked_back = "Você quer saber sobre a revogação da medida ou da prisão preventiva?"
  assert faults(asked_back, TURN_SHOWN) == ["perguntou em vez de responder"]
  quoted = "Art. 19. As medidas protetivas de urgência poderão…\n\nFonte: Lei 11.340, art. 19."
  assert faults(quoted, TURN_SHOWN) == ["só transcreveu o artigo"]


def test_speeds_split_reading_the_prompt_from_writing_the_reply() -> None:
  usage = {"prompt_tokens": 5000, "completion_tokens": 300}
  measured = speeds(usage, asked=10.0, first=12.0, done=22.0)
  assert measured == {
    "input_tokens": 5000,
    "output_tokens": 300,
    "input_per_second": 2500.0,
    "output_per_second": 30.0,
  }
  assert speeds({}, 1.0, 0.0, 2.0)["input_per_second"] == 0.0  # no piece ever arrived


def test_a_rewrite_sees_its_fault_and_cross_referenced_articles_pass() -> None:
  custody = Hit(
    "cc, art. 1.634", "Código Civil", "1.634", "Art. 1.634. ... nos termos do art. 1.584;"
  )
  turn = with_context("Ele pode mudar com meu filho?", [custody])
  assert faults("Pelo art. 1.634, nos termos do art. 1.584, os dois decidem.", turn) == []
  assert faults("Pelo art. 1.583 a guarda é dividida.", turn) == [
    "citou trecho não mostrado: art. 1.583"
  ]
  messages = [{"role": "user", "content": turn}]
  again = rewrite(messages, "Pelo art. 1.583 a guarda é dividida.", ["citou trecho não mostrado"])
  assert [m["role"] for m in again] == ["user", "assistant", "user"]
  assert again[-1]["content"].startswith("Reescreva a resposta corrigindo isto: citou trecho")


def test_sources_mark_only_what_the_answer_cites() -> None:
  ruling = Hit("stj", "STJ, acórdão AgRg no REsp 1775341", "*", "texto")
  other = Hit("lmp, art. 5", LMP, "5º", "Art. 5º ...")
  answer = "Pelo art. 19, § 3º, e pelo REsp 1775341, peça a revisão; veja também [3]."
  assert cited_in(answer, [REVIEW, ruling, other]) == [True, True, True]
  assert cited_in("Pelo art. 19 peça a revisão.", [REVIEW, ruling, other]) == [True, False, False]
  assert cited_in("Pelo art. 190 peça.", [REVIEW]) == [False]
