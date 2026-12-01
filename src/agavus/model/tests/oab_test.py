"""Bar-exam questions normalize cleanly and the newest exams never reach training or the index."""

import json
from pathlib import Path

from agavus.model import oab

YEAR, EXAM_18, EXAM_38, EXAM_43, YEAR_19 = 2018, 18, 38, 43, 2019

ROW = {
  "id": "2018-25_12",
  "exam_id": "2018-25",
  "exam_year": "2018",
  "question_type": "CIVIL",
  "nullified": "False",
  "question": "Sobre a guarda compartilhada, assinale a afirmativa correta.",
  "choices": "{'text': ['a', 'b', 'c', 'd'], 'label': ['A', 'B', 'C', 'D']}",
  "answerKey": "C",
}


def _write(path: Path, *rows: dict[str, str]) -> Path:
  path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
  return path


def test_questions_normalize_and_bad_rows_are_skipped(tmp_path: Path) -> None:
  broken = {**ROW, "id": "x", "answerKey": "E"}
  annulled = {**ROW, "id": "y", "nullified": "True"}
  found = list(oab.questions(_write(tmp_path / "q.jsonl", ROW, broken, annulled)))
  assert [q.id for q in found] == ["2018-25_12", "y"]
  first = found[0]
  assert first.options == ("a", "b", "c", "d") and first.answer == "C" and first.year == YEAR
  assert first.prompt().endswith("(C) c\n(D) d")
  assert oab.trainable(first) and not oab.trainable(found[1])


def test_exam_numbers_come_from_any_fgv_naming() -> None:
  assert oab.exam_number("29112015184841_CADERNO_TIPO_1_XVIII_EXAME.pdf") == EXAM_18
  assert oab.exam_number("1190578_OABXXXVIII%20-%20Prova%20Tipo%202.pdf") == EXAM_38
  assert oab.exam_number("410294_OAB43%20Gabaritos.pdf") == EXAM_43
  assert oab.exam_number("3286678_OAB193%20Advogado.pdf") is None
  assert oab.exam_year("3286678_OAB193%20Advogado.pdf") == YEAR_19


def test_recent_exams_are_held_out_by_name_or_first_page() -> None:
  assert oab.held_out("158396_OAB%2047%20-%20PADRAO.pdf")
  assert oab.held_out("103500_oab261_gabarito_definitivo.pdf")
  assert oab.held_out("Caderno de Prova - Tipo 2.pdf", "XLIV EXAME DE ORDEM UNIFICADO")
  assert not oab.held_out("Caderno de Prova - Tipo 2.pdf", "XXX EXAME DE ORDEM UNIFICADO")
  assert not oab.held_out("84844_oab242_gabarito_definitivo.pdf")


def test_index_passages_skip_held_out_pages_and_annulled_questions(tmp_path: Path) -> None:
  pages = tmp_path / "pages.jsonl"
  rows = [
    {"file": "old.pdf", "page": 1, "held_out": False, "text": "Questão antiga"},
    {"file": "new.pdf", "page": 1, "held_out": True, "text": "Questão recente"},
  ]
  pages.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
  exams = _write(tmp_path / "q.jsonl", ROW, {**ROW, "id": "z", "nullified": "True"})
  found = list(oab.passages(pages, exams))
  assert [p.origin for p in found] == ["fgv:old.pdf#p1", "oab_exams:2018-25_12"]
  assert all(p.kind == "oab" for p in found)
  assert found[1].text.endswith("Gabarito oficial: (C) c")


def test_fgv_files_are_labelled_by_type_and_exam() -> None:
  assert oab.fgv_labels("x_OAB%2042%20-%20PADR%C3%83O%20DE%20RESPOSTA.pdf") == [
    "fonte:fgv",
    "tipo:padrao-de-resposta",
    "exame:42",
  ]
  assert oab.fgv_labels("GABARITOS%20DEFINITIVOS_XXXVI_EXAME_DE_ORDEM.pdf")[1:] == [
    "tipo:gabarito",
    "exame:36",
  ]
  assert oab.fgv_labels("Caderno de Prova - Tipo 2.pdf", "XXX EXAME DE ORDEM") == [
    "fonte:fgv",
    "tipo:caderno",
    "exame:30",
  ]
