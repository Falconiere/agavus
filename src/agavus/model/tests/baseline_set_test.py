"""Baseline test set: what is held out, how written exams are read, and the chat prompts."""

from agavus.model.baseline_set import (
  DIALOGUE_SHARE,
  Item,
  case_exam,
  held_out_dialogue,
  oab_written,
  prompts,
)
from agavus.model.law_search import Hit

ANSWER_DOC = """ORDEM DOS ADVOGADOS DO BRASIL 46º Exame Página 3/6
QUESTÃO 1
ENUNCIADO
Joaquim doou um imóvel a uma filha sem o conhecimento das outras herdeiras.
A) A doação deve ser trazida à colação?
GABARITO COMENTADO
A) Sim, nos termos do Art. 2.002 do CC.
DISTRIBUIÇÃO DOS PONTOS
A) 0,65
QUESTÃO 2
ENUNCIADO
Uma empresa descumpriu um contrato de fornecimento.
GABARITO COMENTADO
Cabe perdas e danos, Art. 389 do CC.
DISTRIBUIÇÃO DOS PONTOS
"""


def _pages(name: str, text: str, held_out: bool = True) -> list[dict[str, object]]:
  return [{"file": name, "page": 1, "held_out": held_out, "text": text}]


def test_written_exam_questions_keep_statement_and_answer_once() -> None:
  civil = _pages("OAB 46 - PADRÃO DE RESPOSTA - B002 - DIREITO CIVIL.pdf", ANSWER_DOC)
  again = _pages("OAB 46 - PADRÃO DE RESPOSTA - B002 - DIREITO CIVIL (v2).pdf", ANSWER_DOC)
  items = oab_written([*civil, *again])
  assert [(item.id, item.area) for item in items] == [
    ("oab46-civil-q1", "F"),
    ("oab46-civil-q2", "civil"),
  ]
  assert "colação" in items[0].messages[0][1] and "GABARITO" not in items[0].messages[0][1]
  assert items[0].reference.startswith("A) Sim") and "DISTRIBUI" not in items[0].reference


def test_training_side_and_other_areas_are_not_test_questions() -> None:
  assert oab_written(_pages("OAB 40 - B002 - DIREITO CIVIL.pdf", ANSWER_DOC, held_out=False)) == []
  assert oab_written(_pages("OAB 46 - B007 - DIREITO DO TRABALHO.pdf", ANSWER_DOC)) == []


def test_one_dialogue_in_ten_is_held_out_and_the_choice_is_stable() -> None:
  digests = [f"{n:064x}" for n in range(2000)]
  chosen = [digest for digest in digests if held_out_dialogue(digest)]
  assert abs(len(chosen) - len(digests) / DIALOGUE_SHARE) < len(digests) / DIALOGUE_SHARE / 3
  assert chosen == [digest for digest in digests if held_out_dialogue(digest)]


def test_only_exam_split_case_situations_become_questions_with_distinct_ids() -> None:
  row: dict[str, object] = {
    "situacao": "Uma mãe pede pensão.",
    "area": "F",
    "perguntas": [{"perspectiva": "genitora", "texto": "Quanto posso pedir?"}],
    "leis": ["Lei 5.478/1968, art. 4º"],
    "chunk": "abc",
  }
  exam = {**row, "split": "exam"}
  items = case_exam([{**row, "split": "train"}, exam, exam])  # one chunk, two situations
  assert [(item.id, item.reference) for item in items] == [
    ("case-abc-0-0", "Lei 5.478/1968, art. 4º"),
    ("case-abc-1-0", "Lei 5.478/1968, art. 4º"),
  ]
  assert items[0].messages == (("user", "Uma mãe pede pensão.\n\nQuanto posso pedir?"),)


def test_prompts_put_the_excerpts_only_in_the_last_user_turn() -> None:
  item = Item(
    "d1", "dialogue", "M", (("user", "Oi"), ("assistant", "Olá"), ("user", "E agora?")), "x"
  )
  hit = Hit("Lei 11.340/2006, art. 22", "Lei 11.340/2006", "22", "Art. 22. O juiz poderá aplicar…")
  (row,) = prompts([item], lambda question: [hit] if question == "E agora?" else [])
  messages = row["messages"]
  assert isinstance(messages, list) and messages[0] == {"role": "user", "content": "Oi"}
  assert messages[-1]["content"].startswith("[1] Lei 11.340/2006, art. 22:\n")
  assert messages[-1]["content"].endswith("Pergunta: E agora?")
