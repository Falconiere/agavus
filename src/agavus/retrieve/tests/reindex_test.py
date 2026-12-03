"""Planalto statutes to embed: indexed articles plus withheld ones, never a domain statute twice."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

from agavus.corpus.statutes import STATUTES
from agavus.retrieve.reindex import WITHHELD, statutes
from agavus.store.live import initialize_planalto

CODE = "https://www.planalto.gov.br/ccivil_03/decreto-lei/del2848compilado.htm"
NAME = "Decreto-Lei nº 2.848, de 7 de dezembro de 1940"


def _withheld(url: str, number: str) -> dict[str, str]:
  return {"license": "public", "url": url, "origin_ref": f"{url}, art. {number}", "text": "Art."}


def test_withheld_articles_join_the_statutes_under_their_laws_name(tmp_path: Path) -> None:
  (tmp_path / "store").mkdir()
  with closing(sqlite3.connect(tmp_path / "store/agathe.db")) as db:
    initialize_planalto(db)
    db.execute(
      "INSERT INTO articles (origin_ref, url, name, number, text) VALUES (?, ?, ?, ?, ?)",
      (f"{CODE}, art. 121", CODE, NAME, "121", "Art. 121. Matar alguém."),
    )
    db.commit()
  folder = tmp_path / WITHHELD
  folder.mkdir(parents=True)
  rows = [_withheld(CODE, "129"), _withheld(STATUTES[0].url, "22")]
  (folder / "del2848.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
  found = list(statutes(tmp_path))
  assert [passage.origin for passage in found] == [f"{NAME}, art. 121", f"{NAME}, art. 129"]
  assert found[1].labels == ("fonte:planalto",)
  only = list(statutes(tmp_path, only_withheld=True))
  assert [passage.origin for passage in only] == [f"{NAME}, art. 129"]
