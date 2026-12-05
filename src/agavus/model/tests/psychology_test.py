"""Child-psychology studies: passages, labels, recent studies first, and their training share."""

import json
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import cast

from agavus.model.article_stage import Prompts, key_of
from agavus.model.law_search import Hit
from agavus.model.psychology import (
  CHOICE,
  CHOICE_SCHEMA,
  JUDGES,
  PER_SOURCE,
  PSYCHOLOGY,
  Source,
  choice_turn,
  choice_written,
  chosen,
  chunks,
  jobs,
  newest,
)
from agavus.model.sft_context import WHOLE
from agavus.model.tests.article_stage_test import FINE
from agavus.model.thinking import salt
from agavus.retrieve.research import Passage

WORDS = "As crianças expostas a conflito intenso entre os pais mostram mais ansiedade e tristeza"


def test_passages_keep_the_body_and_drop_furniture_and_the_reference_list() -> None:
  text = (
    "# Título\n\n![figura](x.png)\n\n"
    + f"{WORDS} segundo a [revisão](https://x.org) feita.\n\n"
    + f"{WORDS} em vários países.\n\n## Referências\n\n"
    + "Silva, A. (2019). Algo citado longamente aqui."
  )
  found = chunks(text, size=120)
  assert found == [f"{WORDS} segundo a revisão feita.", f"{WORDS} em vários países."]
  assert chunks(text)[0].endswith("em vários países.")  # both fit one passage
  titled = f"# Referências Técnicas para Varas de Família\n\n{WORDS} no trabalho pericial."
  assert chunks(titled) == [f"{WORDS} no trabalho pericial."]  # a title, not the reference list


def test_labels_show_year_type_and_translation() -> None:
  study = Source(
    "s",
    "Conflito parental e crianças",
    "Saini, M.; Bala, N.",
    2024,
    "u",
    "en",
    "revisão sistemática",
    "A",
  )
  assert study.label() == (
    "Saini et al. (2024). Conflito parental e crianças (revisão sistemática; tradução do inglês)"
  )
  alone = Source("t", "Estudo", "Souza, R.", 2021, "u", "pt", "estudo empírico", "B")
  assert alone.label() == "Souza (2021). Estudo (estudo empírico)"


def test_recent_studies_give_more_rows_and_come_first_in_the_chat() -> None:
  rows = [{"slug": "new", "year": 2024, "n": n} for n in range(20)]
  rows += [{"slug": "old", "year": 2009, "n": n} for n in range(20)]
  picked = chosen(rows)
  assert sum(r["slug"] == "new" for r in picked) == PER_SOURCE[True]
  assert sum(r["slug"] == "old" for r in picked) == PER_SOURCE[False]
  found = [
    Passage("reference", "psicologia:old#1", "antigo", "Gardner (1998). Antigo https://a"),
    Passage("reference", "psicologia:new#1", "novo", "Saini et al. (2024). Novo https://b"),
  ]
  shown = newest(found)
  assert [h.text for h in shown] == ["novo", "antigo"]
  assert shown[0].name == "Saini et al. (2024). Novo" and shown[0].origin_ref == "https://b"


def _study() -> Hit:
  return Hit(
    "https://x.org/s#1", "Saini et al. (2024). Conflito (revisão sistemática)", WHOLE, WORDS
  )


def _cache_reply(cache: Path, prompts: Prompts, shown: Hit, reply: dict[str, object]) -> None:
  folder = cache / "answers" / prompts.writer
  folder.mkdir(parents=True)
  name = f"{key_of(shown)}-{salt(prompts.teacher, shown.text)}.json"
  (folder / name).write_text(json.dumps(reply, ensure_ascii=False))


def test_a_choice_item_marks_the_letter_and_is_kept_only_when_well_formed(tmp_path: Path) -> None:
  shown = _study()
  prompts = replace(PSYCHOLOGY, teacher=CHOICE, writer="Muse", schema=CHOICE_SCHEMA)
  options = ["É um diagnóstico.", "Mais conflito, mais sofrimento.", "Culpa da criança.", "x", "y"]
  reply = {
    "util": True,
    "pergunta": "Meu filho fica triste depois das brigas. Isso afeta ele?",
    "alternativas": options,
    "correta": "B",
    "esclarecimento": "Segundo Saini et al. (2024) [1], o conflito intenso aumenta a ansiedade.",
  }
  _cache_reply(tmp_path, prompts, shown, reply)
  turn = choice_turn(str(reply["pergunta"]), options, shown)
  answer = f"Alternativa B. {reply['esclarecimento']}"
  for judge in JUDGES:  # the reviewers' verdicts, as they would be cached
    folder = tmp_path / "reviews" / judge
    folder.mkdir(parents=True)
    name = f"{key_of(shown)}-choice-{salt(prompts.rubric, turn, answer)}.json"
    (folder / name).write_text(json.dumps(FINE))
  verdict, row = choice_written(shown, tmp_path, [], prompts)
  messages = cast(list[dict[str, str]], row["messages"])
  assert verdict == "kept" and messages[-1]["content"] == answer
  assert "B) Mais conflito, mais sofrimento." in turn and turn.startswith("[1] Saini et al.")
  broken = tmp_path / "broken"
  _cache_reply(broken, prompts, shown, {**reply, "alternativas": options[:3]})
  assert choice_written(shown, broken, [], prompts)[0] == "malformed choices"


def test_each_passage_gets_both_formats_from_two_different_writers(tmp_path: Path) -> None:
  made = jobs([_study(), _study()], tmp_path, [])
  writers = [cast(Prompts, cast(partial[object], job).args[3]).writer for job in made]
  assert len(made) == 2 * 2 and writers == ["Qwen", "Sonnet", "Sonnet", "Qwen"]
