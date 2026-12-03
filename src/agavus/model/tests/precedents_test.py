"""Precedents become citable passages labeled by their name, never as law articles."""

import json
from pathlib import Path

from agavus.corpus.jurisprudence import TARGET
from agavus.model.law_search import Hit
from agavus.model.precedents import KIND, SOURCE_LABEL, name, passages
from agavus.model.sft_context import WHOLE, with_context

URL = "https://scon.stj.jus.br/SCON/sumstj/toc.jsp?livre=%27536%27.num.&O=JT"
ROW: dict[str, object] = {
  "id": "stj-sumula-536",
  "kind": "sumula",
  "court": "STJ",
  "number": "536",
  "title": "LEI MARIA DA PENHA",
  "text": "A suspensão condicional do processo e a transação penal não se aplicam na hipótese de "
  "delitos sujeitos ao rito da Lei Maria da Penha.",
  "date": "10/06/2015",
  "origin_ref": URL,
  "source": "emidio-trancoso/advocacia-aberta@9577c7197ab0 (MIT)",
}


def test_precedents_keep_their_url_court_and_source(tmp_path: Path) -> None:
  path = tmp_path / TARGET
  path.parent.mkdir(parents=True)
  leaked = ROW | {"id": "stj-acordao-1", "kind": "acordao", "text": "Contato: fulano@exemplo.com"}
  path.write_text("\n".join(json.dumps(row) for row in (ROW, leaked)), encoding="utf-8")
  (found,), skipped = passages(tmp_path)
  assert skipped == 1  # the personal-data scan leaves the second one out
  assert (found.kind, found.origin) == (KIND, f"{URL}#stj-sumula-536")
  assert found.credit.startswith("STJ, Súmula 536 — LEI MARIA DA PENHA (via emidio-trancoso/")
  assert SOURCE_LABEL in found.labels and "tipo:sumula" in found.labels


def test_a_precedent_excerpt_is_labeled_by_its_name() -> None:
  assert name(ROW) == "STJ, Súmula 536"
  shown = with_context("Cabe transação penal?", [Hit(URL, name(ROW), WHOLE, str(ROW["text"]))])
  assert shown.startswith("[1] STJ, Súmula 536:\nA suspensão condicional")
