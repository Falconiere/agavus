"""Typed application settings loaded from the environment."""

import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_NAME = "world"
NAME_ENV_VAR = "AGAVUS_NAME"
DATA_DIR_ENV_VAR = "AGAVUS_DATA_DIR"
DATA_START_ENV_VAR = "AGAVUS_DATA_START"
DATAJUD_KEY_ENV_VAR = "DATAJUD_API_KEY"
MARITACA_KEY_ENV_VAR = "MARITACA_API_KEY"
OPENROUTER_KEY_ENV_VAR = "OPENROUTER_API_KEY"
EXA_KEY_ENV_VAR = "EXA_API_KEY"
FLUENCY_DIR_ENV_VAR = "AGAVUS_FLUENCY_DIR"
CASE_DIR_ENV_VAR = "AGAVUS_CASE_DIR"
RESEARCH_ENCODER_ENV_VAR = "AGAVUS_RESEARCH_ENCODER"
RESEARCH_ENCODERS = ("e5", "qwen3")
DEFAULT_DATA_DIR = "data"
DEFAULT_DATA_START = "2020-01-01"
# CNJ's published public key for the DataJud public API — not a secret.
DEFAULT_DATAJUD_KEY = "cDZHYzlZa0JadVREZDJCendQbXY6SkJlTzNjLV9TRENyQk1RdnFKZGRQdw=="


@dataclass(frozen=True)
class Settings:
  """Immutable, fully typed application configuration."""

  name: str
  data_dir: Path
  data_start: date
  datajud_api_key: str
  learned_device: str = "auto"
  learned_budget_minutes: float = 120.0
  # Lab teacher for Agathe's chat tuning (docs/llm-lab.md §9.5); never shown in repr.
  maritaca_api_key: str = field(default="", repr=False)
  # Lab teachers and reviewers served through OpenRouter (docs/llm-lab.md); never shown.
  openrouter_api_key: str = field(default="", repr=False)
  # The chat's research web search over official sites (server/research.py); never shown.
  exa_api_key: str = field(default="", repr=False)
  # pt-BR fluency workspace (docs/llm-lab.md §1 addendum). It lives outside this repo and its
  # path is machine-specific, so it stays unset unless `.env` names it. `agavus.gpu` reads its
  # training data from here unless `--data` is given.
  fluency_dir: Path | None = None
  # The owner's private case repository (docs/llm-lab.md §3, owner decision 2026-12-01). Read
  # only, redacted before any use; unset unless `.env` names it.
  case_dir: Path | None = None
  # Which local model embeds and searches the research index: "e5" (multilingual-e5-small, CPU)
  # or "qwen3" (Qwen3-Embedding-0.6B; needs torch, uses MPS/CUDA when present).
  research_encoder: str = "e5"


def load_settings() -> Settings:
  """Load settings from `.env` (if present) and the process environment."""
  load_dotenv()
  name = os.environ.get(NAME_ENV_VAR, DEFAULT_NAME).strip()
  data_dir = os.environ.get(DATA_DIR_ENV_VAR, DEFAULT_DATA_DIR).strip()
  start = os.environ.get(DATA_START_ENV_VAR, DEFAULT_DATA_START).strip()
  key = os.environ.get(DATAJUD_KEY_ENV_VAR, DEFAULT_DATAJUD_KEY).strip()
  fluency = os.environ.get(FLUENCY_DIR_ENV_VAR, "").strip()
  case = os.environ.get(CASE_DIR_ENV_VAR, "").strip()
  research = os.environ.get(RESEARCH_ENCODER_ENV_VAR, "e5").strip() or "e5"
  if research not in RESEARCH_ENCODERS:
    raise ValueError(f"{RESEARCH_ENCODER_ENV_VAR} must be one of {RESEARCH_ENCODERS}")
  return Settings(
    name=name or DEFAULT_NAME,
    data_dir=Path(data_dir or DEFAULT_DATA_DIR),
    data_start=date.fromisoformat(start or DEFAULT_DATA_START),
    datajud_api_key=key or DEFAULT_DATAJUD_KEY,
    learned_device=os.environ.get("AGAVUS_LEARNED_DEVICE", "auto").strip() or "auto",
    learned_budget_minutes=float(os.environ.get("AGAVUS_LEARNED_BUDGET_MINUTES", "120")),
    maritaca_api_key=os.environ.get(MARITACA_KEY_ENV_VAR, "").strip(),
    openrouter_api_key=os.environ.get(OPENROUTER_KEY_ENV_VAR, "").strip(),
    exa_api_key=os.environ.get(EXA_KEY_ENV_VAR, "").strip(),
    fluency_dir=Path(fluency) if fluency else None,
    case_dir=Path(case) if case else None,
    research_encoder=research,
  )
