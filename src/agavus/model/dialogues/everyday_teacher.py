"""Everyday Brazilian conversations written by Maritaca S5 for Agathe's chat tuning.

The authored everyday packs hold only eight training situations, so tuning repeated each
answer hundreds of times and the model replied with memorized lines. The teacher writes
varied short dialogues by theme and task kind instead. No source text is sent: the prompt
carries only a theme, a task kind and a seed. Dialogues that mention a subject reserved for
the development or test exam are dropped, so exam families stay out of training.
"""

import json
import random
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial

from agavus.config.settings import load_settings
from agavus.model.dialogues.scenarios import reserved_subjects
from agavus.model.sft import SFT_DIR, Conversation
from agavus.model.teacher import (
  FENCE,
  MODEL,
  Teacher,
  Usage,
  ask,
  gather,
  save_taught,
  teacher_key,
  teacher_parser,
)

SOURCE = "teacher:maritaca-S5:everyday"
LICENSE = "Maritaca S5 output (terms §2); synthetic everyday dialogue, no source text"
EVERYDAY_FILE = SFT_DIR / "everyday-teacher.jsonl"
PER_CALL = 5
MAX_ANSWER_CHARS = 400
THEMES = (
  "cozinha de casa",
  "feira e mercado",
  "esportes amadores",
  "música e instrumentos",
  "plantas e jardinagem",
  "viagens curtas",
  "estudos e escola",
  "trabalho e rotina",
  "animais de estimação",
  "festas populares",
  "transporte na cidade",
  "artesanato e trabalhos manuais",
  "leitura e livros",
  "filmes e séries",
  "consertos domésticos",
  "tempo e clima",
  "compras do mês",
  "amizades e vizinhança",
  "tecnologia no dia a dia",
  "jogos e brincadeiras",
  "organização da casa",
  "passeios no fim de semana",
  "receitas regionais",
  "hobbies novos",
)
TASKS = {
  "cumprimento": (
    "a pessoa cumprimenta, agradece ou se despede; a assistente responde com simpatia, "
    "em uma ou duas frases, e pergunta como pode ajudar quando fizer sentido"
  ),
  "conversa": (
    "a pessoa conta algo que aconteceu; a assistente reage com interesse e comenta um detalhe "
    "concreto do que foi contado; depois a pessoa pergunta que detalhe a assistente destacaria"
  ),
  "explicação": (
    "a pessoa pergunta o que é uma coisa do cotidiano; a assistente define em uma ou duas "
    "frases; depois a pessoa pede um jeito simples de explicar para quem nunca ouviu falar"
  ),
  "restrição": (
    "a pessoa pede um título, uma lista ou uma frase com um limite claro (de palavras, itens ou "
    "uma expressão obrigatória) e a assistente cumpre exatamente o limite"
  ),
  "correção": (
    "a pessoa pede para anotar um horário, um número ou um nome; depois corrige o valor; "
    "a assistente confirma só o valor novo e, perguntada de novo, repete apenas o valor novo"
  ),
  "retomada": (
    "a pessoa conta algo, muda de assunto com uma pergunta curta e depois pede para voltar "
    "ao assunto do começo; a assistente retoma usando o nome da atividade"
  ),
}
SYSTEM = (
  "Você escreve diálogos curtos e naturais em português do Brasil entre uma pessoa e uma "
  "assistente simpática. Tema: {theme}. Tipo: {kind}. Escreva {count} diálogos diferentes "
  "entre si, cada um com 2 a 3 trocas, assuntos concretos e variados dentro do tema, e "
  "respostas da assistente com no máximo três frases, sem emojis, corretas e sem inventar "
  "fatos. Varie o jeito de falar das pessoas (regiões, idades, formalidade). Nunca trate de "
  "leis, processos, violência, saúde ou dinheiro, e a assistente não dá conselhos "
  "profissionais. Semente de variedade: {seed}. "
  'Responda apenas com JSON: {{"dialogos":[{{"trocas":[{{"pessoa":"...","assistente":"..."}}]}}]}}'
)


@dataclass(frozen=True)
class Request:
  """One teacher call: which theme and kind, and a seed that varies the batch."""

  theme: str
  kind: str
  seed: int

  @property
  def ref(self) -> str:
    return f"everyday/{self.kind}/{self.theme}/{self.seed}"


def requests(calls: int, seed: int) -> list[Request]:
  """`calls` requests cycling over every theme and kind, in a seeded order."""
  pairs = [(theme, kind) for theme in THEMES for kind in TASKS]
  random.Random(seed).shuffle(pairs)
  return [Request(*pairs[i % len(pairs)], seed * 100_000 + i) for i in range(calls)]


def request_body(teacher: Teacher, request: Request) -> dict[str, object]:
  """The chat-completions request for one batch of dialogues."""
  system = SYSTEM.format(
    theme=request.theme, kind=TASKS[request.kind], count=PER_CALL, seed=request.seed
  )
  return {
    "model": MODEL,
    "reasoning_effort": teacher.effort,
    "max_tokens": 4000,
    "messages": [
      {"role": "system", "content": system},
      {"role": "user", "content": f"Escreva os {PER_CALL} diálogos agora."},
    ],
  }


def _exchanges(dialogue: object) -> tuple[tuple[str, str], ...]:
  """(role, text) turns of one dialogue, refused when malformed or too long."""
  rounds = dialogue.get("trocas") if isinstance(dialogue, dict) else None
  if not isinstance(rounds, list) or not rounds:
    raise ValueError("each dialogue needs a non-empty 'trocas' list")
  turns: list[tuple[str, str]] = []
  for exchange in rounds:
    said = exchange.get("pessoa") if isinstance(exchange, dict) else None
    answer = exchange.get("assistente") if isinstance(exchange, dict) else None
    if not isinstance(said, str) or not isinstance(answer, str):
      raise ValueError("each exchange needs 'pessoa' and 'assistente' strings")
    if not said.strip() or not answer.strip() or len(answer) > MAX_ANSWER_CHARS:
      raise ValueError("empty or overlong exchange")
    turns += [("user", said.strip()), ("assistant", answer.strip())]
  return tuple(turns)


def parse_dialogues(content: str) -> list[tuple[tuple[str, str], ...]]:
  """Every well-formed dialogue in the teacher's JSON; a malformed one is skipped."""
  found = json.loads(FENCE.sub("", content.strip()))
  dialogues = found.get("dialogos") if isinstance(found, dict) else None
  if not isinstance(dialogues, list):
    raise ValueError("expected an object with a 'dialogos' list")
  kept = []
  for dialogue in dialogues:
    try:
      kept.append(_exchanges(dialogue))
    except ValueError:
      continue
  return kept


def mentions_reserved(turns: Sequence[tuple[str, str]], reserved: Sequence[str]) -> bool:
  """True when any turn names a subject held out for the exam."""
  text = " ".join(said for _, said in turns).casefold()
  return any(subject in text for subject in reserved)


def teach_everyday(
  request: Request, reserved: Sequence[str], teacher: Teacher, usage: Usage
) -> list[Conversation]:
  """Conversations from one call, without any that touch a reserved exam subject."""
  dialogues = parse_dialogues(ask(teacher, request_body(teacher, request), usage))
  return [
    Conversation(turns, SOURCE, f"{request.ref}/{i}", LICENSE)
    for i, turns in enumerate(dialogues)
    if not mentions_reserved(turns, reserved)
  ]


def run_teach_everyday(arguments: Sequence[str]) -> int:
  """`teach-everyday --calls N`: varied everyday dialogues for chat tuning (train only)."""
  parser = teacher_parser("teach-everyday", f"data/{EVERYDAY_FILE}")
  parser.add_argument("--calls", type=int, default=20, help="teacher calls (5 dialogues each)")
  options = parser.parse_args(list(arguments))
  key = teacher_key()
  if not key:
    return 1
  reserved = reserved_subjects()
  jobs = [partial(teach_everyday, r, reserved) for r in requests(options.calls, options.seed)]
  conversations, usage = gather(key, jobs, workers=options.workers, label="teach-everyday")
  out = options.out or load_settings().data_dir / EVERYDAY_FILE
  save_taught("teach-everyday", out, conversations, usage)
  return 0
