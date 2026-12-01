"""Roles become placeholders, identifiers disappear, and the gate refuses what is left over."""

import json
from pathlib import Path

from agavus.model.case import redact, roles, sources
from agavus.model.case.__main__ import passages

ID_LENGTH = 16
SIZE = 60


def _map(vault: Path) -> dict[str, str]:
  return roles.role_map(roles.people(vault / "obsidian-vault"))


def test_people_get_role_placeholders_and_lawyers_get_a_side(vault: Path) -> None:
  mapping = _map(vault)
  assert mapping["João Carlos Pereira"] == "[GENITOR]"
  assert mapping["Lúcia Mendes Rocha"] == "[GENITORA]"
  assert mapping["Bia Pereira"] == "[CRIANÇA]"
  assert mapping["Clara Nunes"] == "[ADVOGADA DO GENITOR]"
  assert mapping["Otávio Lins"] == "[ADVOGADO DA GENITORA]"
  assert mapping["Helena Brito"] == "[JUÍZA]"
  assert mapping["Pereira"] == "[NOME]"  # shared by the father and the child


def test_redaction_keeps_the_law_and_ordinary_words(vault: Path) -> None:
  redactor = redact.redactor(_map(vault))
  text = redactor.redact((vault / "obsidian-vault/processos/autos-principais.md").read_text())
  for gone in ("Clara", "LÚCIA", "Pereira", "12.345", "0701234", "123.456.789", "SQN 210", "pje"):
    assert gone not in text
  for kept in (
    "Lei Maria da Penha",
    "LEI MARIA DA PENHA",
    "tomou leite",
    "[GENITORA]",
    "[CRIANÇA]",
  ):
    assert kept in text
  assert redactor.leaks(text) == []
  assert "name" in redactor.leaks("A testemunha Lúcia falou.") or "name" in redactor.leaks("Mendes")


def test_the_assistant_name_is_not_the_childs(vault: Path) -> None:
  redactor = redact.redactor({"Ágata": "[CRIANÇA]"})
  assert (
    redactor.redact("Agata e ÁGATA; Agathe responde.") == "[CRIANÇA] e [CRIANÇA]; Agathe responde."
  )


def test_partly_masked_tax_ids_are_removed() -> None:
  assert "852" not in redact.redactor({}).redact("gerado pelo usuário 852.***.***-00")


def test_only_allowlisted_note_types_become_chunks(vault: Path) -> None:
  out = vault / "out"
  roles.write_map(vault / "obsidian-vault", out / "roles.json")
  kept, dropped = sources.chunks(vault, redact.load(out / "roles.json"))
  assert len(kept) == 1 and kept[0].kind == "processo" and dropped == {}
  assert "Nunca usar" not in kept[0].text
  assert "autos" not in kept[0].id and len(kept[0].id) == ID_LENGTH


def test_owner_edits_survive_a_refresh(vault: Path) -> None:
  target = vault / "out" / "roles.json"
  roles.write_map(vault / "obsidian-vault", target)
  document = json.loads(target.read_text())
  document["extra"] = {"Escritório Tal": "[ESCRITÓRIO]"}
  document["detected"] = {"Marcos Dias": "[PESSOA]"}
  target.write_text(json.dumps(document))
  roles.write_map(vault / "obsidian-vault", target)
  again = json.loads(target.read_text())
  assert again["extra"] == document["extra"] and again["detected"] == document["detected"]
  assert redact.load(target).redact("Marcos Dias assinou.") == "[PESSOA] assinou."


def test_pieces_respect_the_size_limit() -> None:
  parts = sources.pieces("a" * 50 + "\n\n" + "b" * 30, size=SIZE)
  assert parts == ["a" * 50, "b" * 30]
  assert all(len(part) <= SIZE for part in sources.pieces("c" * 130, size=SIZE))


def test_index_passages_cite_hashes_not_file_names(vault: Path) -> None:
  rows = [{"id": "a1b2c3d4e5f60718", "note": "0f1e2d3c4b5a6978", "kind": "processo", "text": "x"}]
  (item,) = passages(rows)
  assert item.kind == "case" and item.origin == "caso:0f1e2d3c4b5a6978#a1b2c3d4e5f60718"
  assert "redigido" in item.credit
