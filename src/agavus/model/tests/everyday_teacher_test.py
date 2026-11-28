"""Teacher everyday dialogues on synthetic replies: requests, parsing, exam-subject filter."""

import json

import httpx
import pytest

from agavus.corpus.httpfixtures import mock_client
from agavus.model.dialogues.everyday_teacher import (
  LICENSE,
  SOURCE,
  TASKS,
  THEMES,
  Request,
  mentions_reserved,
  parse_dialogues,
  request_body,
  requests,
  teach_everyday,
)
from agavus.model.dialogues.scenarios import reserved_subjects
from agavus.model.teacher import Teacher, Usage

SPENT = 300
REPLY = {
  "dialogos": [
    {"trocas": [{"pessoa": "Oi, tudo bem?", "assistente": "Tudo ótimo! Como posso ajudar?"}]},
    {
      "trocas": [
        {"pessoa": "Fiz pão de queijo hoje.", "assistente": "Que delícia!"},
        {"pessoa": "Ficou bom?", "assistente": "Com certeza."},
      ]
    },
    {"trocas": [{"pessoa": "Plantei alface.", "assistente": ""}]},
    {"trocas": "não é lista"},
  ]
}


def test_requests_cycle_every_theme_and_task_with_distinct_seeds() -> None:
  every = len(THEMES) * len(TASKS)
  found = requests(every + 3, seed=1)
  assert {(r.theme, r.kind) for r in found[:every]} == {(t, k) for t in THEMES for k in TASKS}
  assert len({r.seed for r in found}) == len(found)
  assert found == requests(every + 3, seed=1)


def test_request_names_theme_task_and_asks_for_json_only() -> None:
  with mock_client(lambda _: httpx.Response(500)) as client:
    teacher = Teacher(client, "secret")
  messages = request_body(teacher, Request(THEMES[0], "correção", 7))["messages"]
  assert isinstance(messages, list)
  system = messages[0]["content"]
  assert THEMES[0] in system and TASKS["correção"] in system and "dialogos" in system
  assert "leis" in system


def test_parse_keeps_well_formed_dialogues_only() -> None:
  found = parse_dialogues("```json\n" + json.dumps(REPLY, ensure_ascii=False) + "\n```")
  assert found[0] == (("user", "Oi, tudo bem?"), ("assistant", "Tudo ótimo! Como posso ajudar?"))
  assert [len(turns) for turns in found] == [2, 4]
  for bad in ('{"dialogos": "x"}', "[]", "não é JSON"):
    with pytest.raises(ValueError):
      parse_dialogues(bad)


def test_reserved_subjects_are_dev_and_test_only_and_filter_dialogues() -> None:
  reserved = reserved_subjects()
  assert "pão de queijo" in reserved and "cavaquinho" not in reserved
  assert mentions_reserved((("user", "Fiz PÃO DE QUEIJO"),), reserved)
  assert not mentions_reserved((("user", "Toquei cavaquinho"),), reserved)


def test_teach_everyday_drops_reserved_subjects_and_keeps_provenance() -> None:
  usage = {"prompt_tokens": 50, "completion_tokens": SPENT}
  content = json.dumps(REPLY, ensure_ascii=False)
  answer = httpx.Response(
    200, json={"choices": [{"message": {"content": content}}], "usage": usage}
  )
  request = Request(THEMES[0], "cumprimento", 3)
  spent = Usage()
  with mock_client(lambda _: answer) as client:
    found = teach_everyday(request, ("pão de queijo",), Teacher(client, "secret"), spent)
  assert [c.turns[0][1] for c in found] == ["Oi, tudo bem?"]
  assert (found[0].source, found[0].license) == (SOURCE, LICENSE)
  assert found[0].origin_ref == f"{request.ref}/0"
  assert spent.completion_tokens == SPENT
