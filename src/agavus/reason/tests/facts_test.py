"""Tests for fact extraction (tests folder, synthetic queries)."""

from agavus.reason.facts import extract_facts


def test_descumprimento_facts_grounded() -> None:
  facts = extract_facts("ele descumpriu a medida protetiva de afastamento")
  fields = {fact.field for fact in facts}
  assert {"medida_vigente", "descumprimento"} <= fields
  for fact in facts:
    assert fact.span
    assert fact.value


def test_span_is_verbatim() -> None:
  query = "meu marido me agrediu, tenho medo"
  facts = extract_facts(query)
  assert all(fact.span in query for fact in facts)


def test_negation_guard() -> None:
  facts = extract_facts("ele não descumpriu a medida protetiva")
  assert "descumprimento" not in {fact.field for fact in facts}


def test_no_facts_in_neutral_query() -> None:
  assert extract_facts("qual é o horário de funcionamento do fórum") == ()


def test_alienacao_parental_facts_grounded() -> None:
  query = "a mãe não deixa o pai ver a criança e fala mal dele"
  facts = extract_facts(query)
  assert {"campanha_desqualificacao", "obstaculo_convivencia"} <= {fact.field for fact in facts}
  assert all(fact.span in query for fact in facts)


def test_request_and_support_review_facts_are_grounded() -> None:
  request = extract_facts("quero pedir medida protetiva")
  review = extract_facts("quero revisar os alimentos já fixados porque minha renda mudou")
  assert {"pedido_medida_protetiva"} <= {fact.field for fact in request}
  assert {"revisao_alimentos", "alimentos_fixados", "mudanca_financeira"} <= {
    fact.field for fact in review
  }


def test_clause_scoped_negation_suppresses_only_disputed_fact() -> None:
  facts = extract_facts("ele não descumpriu a medida protetiva, mas me ameaçou")
  fields = {fact.field for fact in facts}
  assert "descumprimento" not in fields
  assert "violencia_domestica" in fields


def test_hypothetical_and_conflicting_facts_do_not_ground_rule_conditions() -> None:
  hypothetical = extract_facts("se ele descumprir a medida protetiva, o que ocorre?")
  conflicting = extract_facts("ele descumpriu a medida protetiva, mas diz que não descumpriu")
  assert {fact.field for fact in hypothetical}.isdisjoint({"medida_vigente", "descumprimento"})
  assert "descumprimento" not in {fact.field for fact in conflicting}


def test_negated_fixed_support_does_not_ground_a_review() -> None:
  facts = extract_facts("quero revisar alimentos não fixados porque minha renda mudou")
  assert "alimentos_fixados" not in {fact.field for fact in facts}
