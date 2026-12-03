"""Case law kept for Agathe: family law and domestic violence only, with its official link."""

import json
from pathlib import Path

from agavus.corpus.jurisprudence import DATA, precedents

STJ = "https://scon.stj.jus.br/SCON/"


def _write(clone: Path, name: str, document: dict[str, object]) -> None:
  path = clone / DATA / name
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")


def _clone(clone: Path) -> None:
  sumulas = {
    "1": {
      "numero": 1,
      "enunciado": "Os alimentos são devidos desde a citação.",
      "status": "ativa",
      "tema": "ALIMENTOS",
      "data": "1990",
      "url": f"{STJ}1",
    },
    "2": {
      "numero": 2,
      "enunciado": "Súmula cancelada sobre alimentos.",
      "status": "cancelada",
      "url": f"{STJ}2",
    },
    "3": {
      "numero": 3,
      "enunciado": "Incide ICMS na energia elétrica.",
      "status": "ativa",
      "url": f"{STJ}3",
    },
  }
  _write(clone, "sumulas_stj.json", {"sumulas": sumulas})
  for name in ("sumulas_stf.json", "sumulas_vinculantes.json"):
    _write(clone, name, {"sumulas": {}})
  tese = {
    "id": "JT_9_T1",
    "edicao": 9,
    "edicao_titulo": "MEDIDAS PROTETIVAS NA LEI MARIA DA PENHA",
    "tese_numero": 1,
    "enunciado": "A medida protetiva dispensa inquérito.",
    "data_publicacao": "2020",
    "url": f"{STJ}jt",
  }
  _write(clone, "jt_stj.json", {"teses": {"JT_9_T1": tese}})
  _write(clone, "flash_temas_stj.json", {"temas": {}})
  _write(clone, "temas_rg_stf.json", {"temas": {}})
  _write(clone, "informativo_stf.json", {"informativos": {}})
  espelhos = {
    "a": {
      "id": "a",
      "classe": "REsp",
      "numeroProcesso": "1",
      "orgao": "SEGUNDA SEÇÃO",
      "ementa": "DIREITO TRIBUTÁRIO. ICMS. SUPERMERCADOS. Venda de alimentos.",
      "links": {"consultaProcessual": "https://processo.stj.jus.br/a"},
    },
    "b": {
      "id": "b",
      "classe": "REsp",
      "numeroProcesso": "2",
      "orgao": "SEGUNDA SEÇÃO",
      "ementa": "DIREITO DE FAMÍLIA. GUARDA COMPARTILHADA DOS FILHOS. Convivência.",
      "links": {"consultaProcessual": "https://processo.stj.jus.br/b"},
    },
  }
  _write(clone, "espelhos_stj.json", {"espelhos": espelhos})


def test_family_and_protection_precedents_keep_their_official_link(tmp_path: Path) -> None:
  _clone(tmp_path)
  found = {item.id: item for item in precedents(tmp_path, "9577c7197ab03776")}
  assert set(found) == {"stj-sumula-1", "stj-tese-JT_9_T1", "stj-acordao-b"}
  assert found["stj-sumula-1"].origin_ref == f"{STJ}1"  # cancelled and tax súmulas left out
  assert found["stj-acordao-b"].origin_ref == "https://processo.stj.jus.br/b"  # from `links`
  assert found["stj-tese-JT_9_T1"].source.startswith(
    "emidio-trancoso/advocacia-aberta@9577c7197ab0"
  )
