"""Research before Agathe answers: Gemma 4 alone calls tools, the chat runs them and shows them."""

import json
from typing import cast

from agavus.model.law_search import Hit
from agavus.model.sft_context import WHOLE
from agavus.server.gemma import Gemma, answer
from agavus.server.research import ROUNDS, Steps, Tools, research, run, web_hit
from agavus.server.tests.local import Respond, local_server, streamed

LMP = "Lei nº 11.340, de 7 de agosto de 2006"
REVIEW = Hit("lmp, art. 19", LMP, "19", "Art. 19. As medidas protetivas de urgência poderão…")
ORDER = Hit("lmp, art. 22", LMP, "22", "Art. 22. Constatada a prática de violência doméstica…")
QUESTION = "Como revogar a medida protetiva?"
CALLS = 4  # tool calls the first test's researcher makes over its two rounds


def _tools(asked: list[str]) -> Tools:
  def web(query: str) -> list[Hit]:
    asked.append(query)
    return [web_hit("https://www.stj.jus.br/noticia", "Revisão de medida protetiva", "texto")]

  return Tools(
    law=lambda _: [REVIEW],
    article=lambda law, number: ORDER if (law, number) == ("Lei 11.340/2006", "22") else None,
    precedents=lambda _: [],
    web=web,
  )


def _calls(*calls: tuple[str, dict[str, str]]) -> tuple[str, str]:
  """A non-streamed reply whose message calls these tools."""
  listed = [
    {"id": f"c{n}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
    for n, (name, args) in enumerate(calls)
  ]
  message = {"role": "assistant", "content": "", "tool_calls": listed}
  return "application/json", json.dumps({"choices": [{"message": message}]})


def _researched(respond: Respond, asked: list[str]) -> tuple[list[str], list[Hit]]:
  """The notes and excerpts of a research against a local server answering with `respond`."""
  with local_server(respond) as url:
    return _drain(research(url, "gemma", _tools(asked), QUESTION, []))


def _recording(replies: list[tuple[str, str]], seen: list[dict[str, object]]) -> Respond:
  """A server reply function that hands out `replies` in turn and keeps every request body."""

  def respond(body: dict[str, object]) -> tuple[str, str]:
    seen.append(body)
    return replies.pop(0)

  return respond


def _drain(steps: Steps) -> tuple[list[str], list[Hit]]:
  notes = []
  while True:
    try:
      notes.append(next(steps))
    except StopIteration as done:
      return notes, list(done.value)


def test_tool_calls_run_until_the_researcher_stops_and_personal_data_stays_home() -> None:
  replies = [
    _calls(
      ("search_law", {"query": "revogação de medida protetiva"}),
      ("get_article", {"law": "Lei 11.340/2006", "number": "22"}),
    ),
    _calls(
      ("web_search", {"query": "medida protetiva CPF 123.456.789-09"}),
      ("search_law", {"query": "revisão de medida protetiva"}),
    ),
    _calls(),
  ]
  seen: list[dict[str, object]] = []
  respond = _recording(replies, seen)
  asked: list[str] = []
  notes, found = _researched(respond, asked)
  assert found == [REVIEW, ORDER] and len(notes) == CALLS and asked == []
  assert notes[1].startswith("Lendo o artigo: Lei 11.340/2006 22 (1)")
  messages = cast(list[dict[str, str]], seen[-1]["messages"])
  tool_turns = [m for m in messages if m["role"] == "tool"]
  # The last request carries the first round's results; ROUNDS = 2 ends after the second.
  assert len(tool_turns) == CALLS // 2 and tool_turns[1]["content"].startswith(f"{LMP}, art. 22:")


def test_research_stops_after_the_last_round_or_when_the_server_fails() -> None:
  calls = 0

  def respond(_: dict[str, object]) -> tuple[str, str]:
    nonlocal calls
    calls += 1
    return _calls(("web_search", {"query": "guarda compartilhada"}))

  notes, found = _researched(respond, [])
  assert calls == ROUNDS and len(notes) == ROUNDS and len(found) == 1
  assert _drain(research("http://127.0.0.1:9", "gemma", _tools([]), QUESTION, [])) == ([], [])


def test_web_pages_are_labeled_research_and_unknown_tools_find_nothing() -> None:
  page = web_hit("https://www.stj.jus.br/x", "Guarda e mudança", "…")
  assert page.name == "Pesquisa em stj.jus.br: Guarda e mudança" and page.number == WHOLE
  assert run(_tools([]), "delete_everything", {"query": "x"}) == []
  assert run(_tools([]), "search_law", {}) == []


def test_the_chat_shows_the_research_then_answers_from_its_excerpts_first() -> None:
  replies = [_calls(("get_article", {"law": "Lei 11.340/2006", "number": "22"})), _calls()]

  def respond(body: dict[str, object]) -> tuple[str, str]:
    return (
      replies.pop(0) if "tools" in body else streamed("Pelo art. 22, o juiz afasta o agressor.")
    )

  with local_server(respond) as url:
    gemma = Gemma(url, "agathe", lambda *_: [REVIEW, ORDER])
    researched = Gemma(
      url, "agathe", gemma.hits, research=lambda q, e: research(url, "g", _tools([]), q, e)
    )
    events = [json.loads(raw) for raw in answer(researched, [("user", QUESTION)])]
  assert [next(iter(e)) for e in events] == ["thinking", "text", "metrics"]
  assert events[-1]["metrics"]["researched"] == 1
  assert [s["number"] for s in events[-1]["sources"]] == ["22", "19"]  # research first, once each


def test_a_researcher_that_skips_searching_is_asked_once() -> None:
  replies = [_calls(), _calls(("search_law", {"query": "revogação de medida protetiva"})), _calls()]
  seen: list[dict[str, object]] = []
  respond = _recording(replies, seen)
  notes, found = _researched(respond, [])
  assert found == [REVIEW] and len(notes) == 1
  asked = cast(list[dict[str, str]], seen[1]["messages"])
  assert asked[-1]["content"].startswith("Pesquise antes de parar")
  assert _researched(lambda _: _calls(), []) == ([], [])  # asked once, then it may stop
