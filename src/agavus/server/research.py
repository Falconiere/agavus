"""Research before Agathe answers: Gemma 4 alone calls tools, the chat runs them.

Agathe's adapter lost Gemma 4's tool calling (1 of 16 calls on the MacBook probe, 2026-12-04,
against 15 of 16 for Gemma alone), so the research is split: Gemma 4 alone, served beside her,
reads the question and calls four tools for up to ROUNDS rounds: the law store by meaning, one
official article by law and number, STF/STJ precedents, and a web search limited to official
sites (Exa). Whatever they find joins the excerpts Agathe answers from; she still cites only
what is shown, and web pages are labeled research, never law. Searches carry only the legal
subject: a query with personal data never leaves the machine.
"""

import json
import urllib.request
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass
from urllib.parse import urlparse

from exa_py import Exa
from exa_py.errors import ExaTimeoutError

from agavus.corpus.anonymize import contains_personal_data
from agavus.model.law_search import Hit
from agavus.model.sft_context import WHOLE, cited

ROUNDS = 2  # tool rounds at most; each takes ~3 s on the MacBook plus the searches
SHOWN_TO_MODEL = 400  # characters of each found excerpt the researcher reads back
OFFICIAL = ("planalto.gov.br", "jus.br", "def.br", "leg.br", "gov.br")  # law, courts, Defensorias
WEB_RESULTS = 4
SYSTEM = (
  "Você pesquisa para Agathe, assistente de direito de família e da Lei Maria da Penha no "
  "Brasil. Leia a pergunta e use as ferramentas para achar a lei e os precedentes que a "
  "respondem: artigos por tema, um artigo pelo número, súmulas e decisões, sites oficiais e, "
  "quando a pergunta toca o bem-estar de uma criança, estudos de psicologia. "
  "Nas buscas escreva só o tema jurídico, nunca nomes, documentos ou fatos pessoais. Quando "
  "tiver o bastante, pare sem responder."
)
NUDGE: dict[str, object] = {
  "role": "user",
  "content": "Pesquise antes de parar: chame search_law e search_precedents com o tema "
  "jurídico da pergunta e, se ela envolve uma criança, search_psychology.",
}
type Turns = Sequence[tuple[str, str]]
type Find = Callable[[str], Sequence[Hit]]
type Steps = Generator[str, None, list[Hit]]  # notes for the chat, then the excerpts found


@dataclass(frozen=True)
class Tools:
  """What each tool runs: the store by meaning, one article, precedents, official web pages."""

  law: Find
  article: Callable[[str, str], Hit | None]
  precedents: Find
  web: Find
  psychology: Find = lambda _: []  # graded child-psychology studies, newest first


def _tool(name: str, about: str, **fields: str) -> dict[str, object]:
  properties = {key: {"type": "string", "description": text} for key, text in fields.items()}
  parameters = {"type": "object", "properties": properties, "required": list(fields)}
  return {
    "type": "function",
    "function": {"name": name, "description": about, "parameters": parameters},
  }


SUBJECT = "tema jurídico, sem dados pessoais"
SPECS = [
  _tool("search_law", "Artigos de lei brasileira sobre um tema.", query=SUBJECT),
  _tool(
    "get_article",
    "Texto oficial de um artigo.",
    law="a lei, ex.: 'Lei 11.340/2006' ou 'Código Civil'",
    number="o número do artigo, ex.: '22' ou '1.584'",
  ),
  _tool("search_precedents", "Súmulas e decisões do STF e do STJ sobre um tema.", query=SUBJECT),
  _tool("web_search", "Páginas oficiais (Planalto, tribunais, Defensorias).", query=SUBJECT),
  _tool(
    "search_psychology",
    "Estudos de psicologia sobre crianças na separação dos pais e alienação parental.",
    query=SUBJECT,
  ),
]
NOTES = {
  "search_law": "Buscando na lei",
  "get_article": "Lendo o artigo",
  "search_precedents": "Buscando precedentes",
  "web_search": "Pesquisando em sites oficiais",
  "search_psychology": "Buscando estudos de psicologia",
}


def web_hit(url: str, title: str, text: str) -> Hit:
  """An official page as an excerpt, labeled as research so it is never taken for law."""
  site = urlparse(url).netloc.removeprefix("www.")
  return Hit(url, f"Pesquisa em {site}: {title.strip() or site}", WHOLE, text)


def official_web(key: str) -> Find:
  """Exa's search over official sites (OFFICIAL), as research excerpts; none without a key or
  when Exa fails (US$ 0.007 a search, 2026-12-04)."""
  if not key:
    return lambda _: []
  client = Exa(key)

  def find(query: str) -> list[Hit]:
    try:
      results = client.search(
        query,
        num_results=WEB_RESULTS,
        include_domains=list(OFFICIAL),
        contents={"highlights": True},
      ).results
    except (ExaTimeoutError, OSError, ValueError):
      return []
    return [web_hit(r.url, r.title or "", " … ".join(r.highlights or [])) for r in results]

  return find


def run(tools: Tools, name: str, arguments: dict[str, str]) -> list[Hit]:
  """One tool call's excerpts; an unknown tool, a missing field or personal data finds none."""
  query = arguments.get("query", "").strip()
  if name == "get_article":
    found = tools.article(arguments.get("law", ""), arguments.get("number", ""))
    return [found] if found is not None else []
  if not query or contains_personal_data(query):
    return []
  chosen = {
    "search_law": tools.law,
    "search_precedents": tools.precedents,
    "web_search": tools.web,
    "search_psychology": tools.psychology,
  }
  return list(chosen[name](query)) if name in chosen else []


def completions(url: str, body: dict[str, object]) -> urllib.request.Request:
  """A POST to an OpenAI-compatible server's chat completions (mlx_lm.server, vLLM)."""
  return urllib.request.Request(
    f"{url}/v1/chat/completions",
    json.dumps(body, ensure_ascii=False).encode(),
    {"Content-Type": "application/json"},
  )


def _post(url: str, body: dict[str, object]) -> dict[str, object]:
  with urllib.request.urlopen(completions(url, body), timeout=120) as reply:
    message: dict[str, object] = json.load(reply)["choices"][0]["message"]
  return message


def _read_back(found: Sequence[Hit]) -> str:
  """What the researcher sees of a call's excerpts: labels and their openings."""
  return "\n\n".join(f"{cited(hit)}: {hit.text[:SHOWN_TO_MODEL]}" for hit in found) or "nada"


def research(url: str, model: str, tools: Tools, question: str, earlier: Turns) -> Steps:
  """Gemma 4 alone calls the tools until it stops or ROUNDS pass; yields a note per call and
  returns the excerpts found, each once. A server failure ends the research, never the answer."""
  messages: list[dict[str, object]] = [{"role": "system", "content": SYSTEM}]
  messages += [{"role": role, "content": text} for role, text in earlier[-4:]]
  messages.append({"role": "user", "content": question})
  found: dict[str, Hit] = {}
  nudged, rounds = False, 0
  while rounds < ROUNDS:  # a nudge (below) does not count as a round
    body = {
      "model": model,
      "messages": messages,
      "tools": SPECS,
      "temperature": 0.0,
      "max_tokens": 600,
      "chat_template_kwargs": {"enable_thinking": False},
    }
    try:
      message = _post(url, body)
    except (OSError, ValueError, KeyError, IndexError):
      break
    calls = message.get("tool_calls")
    if not isinstance(calls, list) or not calls:
      if found or nudged:
        break
      # Always on (owner, 2026-12-05): Gemma often answered without searching, so it is asked
      # once to search; mlx_lm.server has no tool_choice to require a call.
      nudged = True
      messages += [{"role": "assistant", "content": str(message.get("content") or "")}, NUDGE]
      continue
    rounds += 1
    messages.append({"role": "assistant", "content": "", "tool_calls": calls})
    for call in calls:
      name = str(call.get("function", {}).get("name", ""))
      try:
        arguments = dict(json.loads(call["function"].get("arguments") or "{}"))
      except (ValueError, TypeError, KeyError):
        arguments = {}
      hits = run(tools, name, {k: str(v) for k, v in arguments.items()})
      shown = " ".join(str(v) for v in arguments.values())
      yield f"{NOTES.get(name, name)}: {shown} ({len(hits)})\n"
      found.update((hit.origin_ref, hit) for hit in hits if hit.origin_ref not in found)
      reply = {"role": "tool", "tool_call_id": call.get("id", ""), "content": _read_back(hits)}
      messages.append({"name": name, **reply})
  return list(found.values())
