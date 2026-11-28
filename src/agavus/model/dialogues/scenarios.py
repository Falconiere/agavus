"""Build a deterministic family-partitioned exam from authored situations and statute keys."""

from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path

from agavus.taxonomy.areas import FAMILIA, MARIA_DA_PENHA

DAILY = "cotidiano"
KINDS = ("conversa", "explicação", "restrição", "correção", "retomada")
TITLE_WORDS = 8
FAMILY_LAW = "Lei 10.406/2002"
PROTECTION = "Lei 11.340/2006"


@dataclass(frozen=True)
class Turn:
  """Synthetic user input, expected action, optional source key and objective constraints."""

  user: str
  action: str = "conversar"
  ref: str = ""
  anchor: str = ""
  example: str = ""
  require: str = ""
  forbid: str = ""
  max_words: int = 0


@dataclass(frozen=True)
class Scenario:
  """One multi-turn situation, with provenance and its leakage group."""

  family: str
  variant: str
  split: str
  group: str
  turns: tuple[Turn, ...]
  label_source: str = "autoria sintética"

  @property
  def id(self) -> str:
    return f"{self.family}/{self.variant}"


def _rows(name: str) -> Iterator[list[str]]:
  for row in Path(__file__).with_name(name).read_text(encoding="utf-8").splitlines():
    if row and not row.startswith("#"):
      yield row.split("|")


def _daily(row: list[str], answers: list[str], index: int) -> Iterator[Scenario]:
  split, situation, subject, detail, before, after = row
  topic, highlight, definition, explanation, title = answers
  if topic != subject or subject not in title.casefold() or len(title.split()) > TITLE_WORDS:
    raise ValueError(f"invalid daily references for {subject}")
  opening = Turn(situation, example=detail)
  agreed = Turn(
    f"{situation} Quero contar isso na reunião. Anota o horário: {before}.",
    example=f"Anotado, {before}.",
    require=before,
  )
  correction = Turn(
    f"Mudei pra {after}. Confirma só o novo horário.",
    example=after,
    require=after,
    forbid=before,
    max_words=8,
  )
  when = Turn(
    "Qual horário ficou valendo mesmo? Só o horário.",
    example=after,
    require=after,
    forbid=before,
    max_words=4,
  )
  tasks = (
    (
      opening,
      Turn(
        "Que detalhe você destacaria se fosse contar isso pra alguém?",
        example=highlight,
      ),
    ),
    (
      Turn(f"Você pode me explicar o que é {subject}?", example=definition),
      Turn(
        "E como eu explico isso numa conversa com alguém que nunca ouviu falar?",
        example=explanation,
      ),
    ),
    (
      opening,
      Turn(
        f"Cria um título com a expressão “{subject}”, em até oito palavras.",
        example=title,
        require=subject,
        max_words=TITLE_WORDS,
      ),
    ),
    (agreed, correction, when),
    (
      opening,
      Turn("Mudando de assunto: me sugere uma cor pra pintar uma caixa?", example="Que tal azul?"),
      Turn(
        "Voltando ao começo, qual era o assunto? Usa o nome da atividade.",
        example=f"A gente estava falando de {subject}. {highlight}",
        require=subject if subject in situation.casefold() else "",
      ),
    ),
  )
  for kind, turns in zip(KINDS, tasks, strict=True):
    yield Scenario(f"dia-{index:03}", kind, split, DAILY, turns)


def _question(law: str, row: list[str]) -> Turn:
  number, anchor, user = row
  return Turn(user, "citar", f"{law}, art. {number}", anchor)


def _legal(split: str, law: str, rows: list[list[str]]) -> Iterator[Scenario]:
  """Different two-question trajectories share a split with both of their constituent topics."""
  area = FAMILIA if law == FAMILY_LAW else MARIA_DA_PENHA
  items = [_question(law, row) for row in rows]
  for i, opening in enumerate(items):
    family = f"{area.code}-{split}-{i:02}"
    for distance in range(1, min(len(items), 7)):
      other = items[(i + distance) % len(items)]
      turns: tuple[Turn, ...] = (opening, other)
      if distance % 2 == 0:
        # Return to a legal reference after a change of topic.
        turns += (replace(opening, user="E o trecho da primeira pergunta, pode repetir?"),)
      yield Scenario(family, f"citar-{distance}", split, area.code, turns)
    for j, (unclear, missing) in enumerate(NEGATIVES):
      clarify = (
        "Qual é o número do outro artigo que você quer ler?",
        "De qual dos dois documentos você quer saber o prazo?",
      )
      unspecified = Turn(unclear, "esclarecer", example=clarify[j])
      unknown = Turn(missing, "abster")
      yield Scenario(family, f"esclarecer-{j}", split, area.code, (opening, unspecified))
      yield Scenario(family, f"abster-{j}", split, area.code, (opening, unknown))


NEGATIVES = (
  (
    "Agora quero consultar outro artigo dessa lei. Pode transcrever ele?",
    "No processo que eu não mostrei aqui, em que data saiu a última decisão?",
  ),
  (
    "Tenho dois documentos diferentes aqui. Qual é o prazo que aparece naquele lá?",
    "Só com essa lei, dá pra citar a frase exata que a juíza escreveu no meu despacho?",
  ),
)


def reserved_subjects() -> tuple[str, ...]:
  """Casefolded everyday subjects of the development and test situations."""
  return tuple(row[2].casefold() for row in _rows("everyday.txt") if row[0] != "train")


def scenarios() -> tuple[Scenario, ...]:
  """1,000 reserved dialogues and independent development and training families."""
  everyday = zip(_rows("everyday.txt"), _rows("everyday_answers.txt"), strict=True)
  result = [case for i, (row, answers) in enumerate(everyday) for case in _daily(row, answers, i)]
  for filename, law in (("familia.txt", FAMILY_LAW), ("protecao.txt", PROTECTION)):
    rows = list(_rows(filename))
    for split in ("test", "dev", "train"):
      block = [row[1:] for row in rows if row[0] == split]
      candidates = list(_legal(split, law, block))
      if split == "dev":
        # Exercise each action, including the definition and same-article distractor.
        take = 13 if law == PROTECTION else 12
        candidates = sorted(candidates, key=lambda c: (c.variant, c.family))
        by_action = [
          [c for c in candidates if c.turns[-1].action == a]
          for a in ("citar", "abster", "esclarecer")
        ]
        candidates = [by_action[n % len(by_action)][n // len(by_action)] for n in range(take)]
      result.extend(candidates)
  return tuple(result)
