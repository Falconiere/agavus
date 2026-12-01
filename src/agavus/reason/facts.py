"""Extractive fact extraction: every fact grounded by a verbatim query span.

Conservative patterns + negation guard (design §6.1 #1). Facts are boolean
presence flags; a fact without a span never exists.
"""

import re
from dataclasses import dataclass

FACT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
  (
    "medida_vigente",
    re.compile(
      r"medida protetiva(?: de urgência)?(?: vigente| em vigor)?|"
      r"descumpriu a medida protetiva|descumprimento de medida protetiva",
      re.IGNORECASE,
    ),
  ),
  ("descumprimento", re.compile(r"descumpriu|descumprimento|violou a medida", re.IGNORECASE)),
  (
    "violencia_domestica",
    re.compile(
      r"violência doméstica|me agrediu|agressão|me ameaçou|ameaça de morte|"
      r"violência psicológica|violência patrimonial",
      re.IGNORECASE,
    ),
  ),
  (
    "contexto_familiar",
    re.compile(
      r"marido|esposo|companheiro|ex-marido|ex-namorado|namorado|pai dos meus filhos",
      re.IGNORECASE,
    ),
  ),
  ("urgencia", re.compile(r"urgente|urgência|imediat|risco|tenho medo|com medo", re.IGNORECASE)),
  (
    "campanha_desqualificacao",
    re.compile(
      r"fala mal|desqualifica|fazendo a cabeça|campanha de desqualificação",
      re.IGNORECASE,
    ),
  ),
  (
    "obstaculo_convivencia",
    re.compile(
      r"impede (?:a )?(?:visita|convivência)|dificulta (?:a )?(?:visita|convivência)|"
      r"não deixa (?:eu |o pai |a mãe )?ver (?:o |a |meu |minha )?(?:filh[oa]|criança)",
      re.IGNORECASE,
    ),
  ),
  (
    "pedido_medida_protetiva",
    re.compile(
      r"(?:quero|preciso|venho)?\s*(?:pedir|solicitar|requerer)\s+"
      r"(?:uma\s+)?medida protetiva",
      re.IGNORECASE,
    ),
  ),
  (
    "revisao_alimentos",
    re.compile(
      r"(?:rever|revisar|revisão|reajustar|reduzir|majorar)\s+(?:os\s+)?"
      r"(?:alimentos|pensão)|(?:revisão|reajuste)\s+(?:dos\s+)?(?:alimentos|pensão)",
      re.IGNORECASE,
    ),
  ),
  (
    "alimentos_fixados",
    re.compile(
      r"(?:alimentos|pensão)(?:\s+\w+){0,5}\s+(?:já\s+)?"
      r"(?:fixad[oa]s?|estabelecid[oa]s?)|(?:já\s+)?(?:fixad[oa]s?|estabelecid[oa]s?)"
      r"(?:\s+\w+){0,5}\s+(?:alimentos|pensão)",
      re.IGNORECASE,
    ),
  ),
  (
    "mudanca_financeira",
    re.compile(
      r"mudança(?:\s+na)?\s+(?:situação\s+)?financeira|perdi\s+(?:o\s+)?emprego|"
      r"(?:renda|salário)\s+(?:mudou|diminuiu|aumentou)|desempreg",
      re.IGNORECASE,
    ),
  ),
)
CLAUSE_BREAK = re.compile(r"[.;!?]|\b(?:mas|porém|contudo)\b", re.IGNORECASE)
NEGATED = re.compile(r"\b(?:não|nunca|jamais)\s*$", re.IGNORECASE)
NEGATED_FIXED = re.compile(
  r"\b(?:não|nunca|jamais)\s+(?:fixad[oa]s?|estabelecid[oa]s?)", re.IGNORECASE
)
HYPOTHETICAL = re.compile(r"\b(?:se|caso|suponha|hipoteticamente)\b", re.IGNORECASE)


@dataclass(frozen=True)
class Fact:
  """One grounded fact: field, presence, and the verbatim span proving it."""

  field: str
  value: bool
  span: str


def extract_facts(query: str) -> tuple[Fact, ...]:
  """Facts present in the query, each with its grounding span."""
  facts = []
  for field, pattern in FACT_PATTERNS:
    matches = tuple(pattern.finditer(query))
    grounded = [
      match for match in matches if not _qualified(field, query, match.start(), match.group(0))
    ]
    if grounded and len(grounded) == len(matches):
      facts.append(Fact(field=field, value=True, span=grounded[0].group(0)))
  return tuple(facts)


def _qualified(field: str, query: str, start: int, span: str) -> bool:
  """Whether a mention is negated or hypothetical within its own clause."""
  clause_start = max((match.end() for match in CLAUSE_BREAK.finditer(query[:start])), default=0)
  prefix = query[clause_start:start]
  fixed_negative = field == "alimentos_fixados" and NEGATED_FIXED.search(span)
  return bool(NEGATED.search(prefix) or fixed_negative or HYPOTHETICAL.search(prefix))
