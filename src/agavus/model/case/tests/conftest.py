"""A small synthetic case vault (invented people only) shared by the case tests."""

from pathlib import Path

import pytest

PEOPLE = {
  "pessoas/joao-carlos-pereira.md": ("João Carlos Pereira", "Pai de Bia — Requerido", ""),
  "pessoas/lucia-mendes-rocha.md": ("Lúcia Mendes Rocha", "Mãe de Bia — Requerente", ""),
  "pessoas/bia-pereira.md": ("Bia Pereira", "Filha do casal", ""),
  "pessoas/clara-nunes.md": ("Clara Nunes", "Advogada de João (cível)", ""),
  "pessoas/otavio-lins.md": ("Otávio Lins", "Advogado de Lúcia (parte contrária)", ""),
  "magistrados/helena-brito.md": ("Helena Brito", "", "Juíza do juizado"),
}
DOCKET = """---
tipo: processo
title: "Autos"
---
Assinado eletronicamente por: Clara Nunes - OAB/DF 12.345
Processo 0701234-56.2026.8.07.0016. Requerente LÚCIA MENDES ROCHA, CPF 123.456.789-00,
residente na SQN 210 Bloco C apto 301. Requerido João Carlos Pereira.

A Lei Maria da Penha (LEI MARIA DA PENHA) garante medidas protetivas. Bia tomou leite.
Ver [[pessoas/bia-pereira|a filha]] e https://pje.tjdft.jus.br/x?id=123456789.
"""


@pytest.fixture
def vault(tmp_path: Path) -> Path:
  root = tmp_path / "case"
  for relative, (title, papel, relacao) in PEOPLE.items():
    path = root / "obsidian-vault" / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    front = f'---\ntitle: "{title}"\npapel: "{papel}"\nrelacao: "{relacao}"\n---\nNota.\n'
    path.write_text(front, encoding="utf-8")
  docket = root / "obsidian-vault" / "processos" / "autos-principais.md"
  docket.parent.mkdir(parents=True, exist_ok=True)
  docket.write_text(DOCKET, encoding="utf-8")
  strategy = root / "obsidian-vault" / "argumentacao" / "estrategia.md"
  strategy.parent.mkdir(parents=True, exist_ok=True)
  strategy.write_text("---\ntipo: estrategia\n---\nNunca usar.\n", encoding="utf-8")
  return root
