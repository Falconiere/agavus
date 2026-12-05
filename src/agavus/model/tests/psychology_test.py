"""Child-psychology studies: passages, labels, recent studies first, and their training share."""

from agavus.model.psychology import PER_SOURCE, Source, chosen, chunks, newest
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
