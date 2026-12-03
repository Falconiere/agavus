"""Search recall: the articles a reference cites, and which of them the excerpt labels show."""

from agavus.model.baseline_set import Item
from agavus.model.named_recall import cited, found, recall, shown


def test_law_first_citations_are_the_ones_counted() -> None:
  case = (
    "Lei 11.340/2006, art. 19, §§ 4º e 5º; Código Civil, art. 1.583; ECA (Lei 8.069/1990), art. 19"
  )
  assert cited(case) == {("11340", "19"), ("10406", "1583"), ("8069", "19")}
  # A quoted article cites another law inside; only its source line counts.
  dialogue = (
    "Art. 44. O art. 129 do Decreto-Lei nº 2.848...\n\n"
    "Fonte: Lei nº 11.340, de 7 de agosto de 2006, art. 44."
  )
  assert cited(dialogue) == {("11340", "44")}


def test_law_after_citations_name_the_law_when_they_can() -> None:
  answer = (
    "A) Sim, nos termos do Art. 1.659, inciso I, do CC. B) Conforme o Art.1302, caput, do \n"
    "Código Civil e o Art. 932, inciso I, e no Art. 933, ambos do Código Civil. C) Art. 56, § 1º, "
    "da Lei nº 6.015/1973."
  )
  assert cited(answer) == {
    ("10406", "1659"),
    ("10406", "1302"),
    ("", "932"),
    ("10406", "933"),
    ("6015", "56"),
  }


def test_an_article_is_found_by_number_and_by_law_where_known() -> None:
  turn = (
    "[1] Lei nº 10.406, de 10 de janeiro de 2002, art. 1.659:\nArt. 1.659. ...\n\n"
    "[2] Lei nº 13.105, de 16 de março de 2015, ementa:\nCódigo.\n\nPergunta: ?"
  )
  labels = shown(turn)
  assert labels == [("10406", "1659")]
  needed = [("10406", "1659"), ("", "1659"), ("13105", "1659")]
  assert [found([article], labels) for article in needed] == [1, 1, 0]
  item = Item("q", "oab-written", "civil", (("user", "?"),), "Art. 1.659 do CC e Art. 2 do CPC.")
  assert recall([item], {"q": labels})["oab-written"] == (1, 2)
