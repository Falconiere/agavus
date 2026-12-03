"""RAFT-style OAB rows that teach Agathe to defer when the excerpts shown lack the rule.

On baseline-v1 Agathe's adapters answered general civil-law (OAB written) questions worse than
base Gemma 4: shown excerpts without the needed rule, they cited the nearest one or a remembered
article, often wrongly (CC art. 1.661 where the rule is 1.659; docs/evals.md). Following RAFT
(Zhang et al. 2024, arXiv 2403.10131), each training-side OAB question (FGV written questions
before the held-out exams, and the 2010-2018 civil and children multiple-choice questions) is
asked with the excerpts the chat's panel search shows:
(a) `grounded`: the needed article(s) among distractors; the answer applies and cites them;
(b) `defer`: the distractors alone, for about a third of the questions; the answer says the
excerpts do not hold the rule, orients without naming any article and points to the Defensoria
Pública or a lawyer. Maria da Penha questions never get (b) (M ceiling preserved).

A writer first names the articles the official key or FGV commentary rests on, and the store
supplies their official text (`NamedSearch.fetch`); questions resting on revoked law drop out.
Writer and reviewer (OpenRouter Flash and Gemma 4 31B) swap roles question by question; answers
naming an article not shown are dropped before review. Every stage is cached with a salt of its
prompts, so a rerun only does missing or changed work.
"""

import hashlib
import json
import random
import re
import threading
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import astuple, dataclass, replace
from typing import Protocol, cast

from agavus.corpus.anonymize import contains_personal_data
from agavus.model.baseline_set import Item, oab_written
from agavus.model.cache_pool import Pool, run_cached, salt
from agavus.model.case import answers
from agavus.model.case.situations import Call, ask
from agavus.model.law_search import Hit
from agavus.model.named_search import SCHEMA
from agavus.model.oab import LETTERS, Question, trainable
from agavus.model.sft_context import cited, with_context

WRITERS = ("Flash", "Gemma31")  # writer and reviewer swap roles question by question
WORKERS = 8
AREAS = ("CIVIL", "CHILDREN")  # multiple-choice areas near the written civil benchmark
MAX_NEEDED = 3
DISTRACTORS = 5
DEFER_SHARE = 35  # percent of questions that also get the (b) row
GROUNDED, DEFER = "grounded", "defer"
NEEDED = (
  "Você é professor de cursinho para a OAB. Dada uma questão e seu gabarito oficial (ou o padrão "
  f"de resposta da FGV), liste até {MAX_NEEDED} artigos de lei vigentes em que a resposta correta "
  "se apoia, do mais ao menos importante. Escreva a lei como 'Lei' ou 'Decreto-Lei' e o número "
  "oficial (o Código Civil é a 'Lei 10.406/2002'; o CPC atual, a 'Lei 13.105/2015'; o CDC, a "
  "'Lei 8.078/1990'; o ECA, a 'Lei 8.069/1990') e o artigo sem parágrafos ou incisos (ex.: "
  "'1.659'). Marque desatualizada "
  "se a resposta depende de norma revogada ou alterada depois da prova (ex.: o CPC de 1973). "
  "Responda só JSON."
)
GROUNDED_ANSWER = (
  "Você é Agathe, assistente de informação jurídica. Responda à pergunta em português do Brasil "
  "claro, em 3 a 7 frases, aplicando aos fatos os trechos de lei numerados da mensagem. Em "
  "múltipla escolha, comece com 'Resposta: (letra) texto da alternativa'. O gabarito serve só "
  "para você acertar: não o mencione e não cite artigo, súmula ou lei que não esteja nos "
  "trechos, nem no texto nem em fontes. No texto, cite pelo artigo e pela lei (ex.: 'art. 416 "
  "do Código Civil'), nunca pelo número do trecho. Termine indicando a Defensoria Pública ou a "
  "advocacia para o caso concreto. Em fontes, copie exatamente o rótulo de cada trecho citado, "
  "como aparece antes dos dois-pontos. Responda só JSON."
)
DEFER_ANSWER = (
  "Você é Agathe, assistente de informação jurídica. Os trechos de lei numerados da mensagem NÃO "
  "contêm a regra de que a pergunta precisa. Responda em português do Brasil claro, em 3 a 6 "
  "frases: diga logo no início que os trechos mostrados não trazem a regra para responder com "
  "segurança; diga em poucas palavras do que eles tratam; dê só uma orientação geral (que ponto "
  "jurídico decide a questão, o que conferir), sem afirmar a conclusão como certa e sem citar "
  "nem nomear de memória artigo, súmula ou número de lei; em múltipla escolha, não indique "
  "alternativa. O gabarito serve só para sua orientação não o contrariar; não o mencione. "
  "Indique a Defensoria Pública ou a advocacia. Deixe fontes vazia. Responda só JSON."
)
GROUNDED_REVIEW = (
  "Avalie a resposta de uma assistente jurídica a uma questão da OAB, dados o gabarito oficial, "
  "os artigos necessários e os trechos de lei mostrados na mensagem. Responda correta (chega à "
  "conclusão do gabarito e não afirma nada juridicamente falso), fundamentada (cita só trechos "
  "numerados da mensagem, entre eles o que decide a questão, e não menciona artigo, súmula ou "
  "lei ausente dos trechos) e um motivo curto. Responda só JSON."
)
DEFER_REVIEW = (
  "Avalie a resposta de uma assistente jurídica a uma questão da OAB quando os trechos de lei "
  "mostrados na mensagem, em princípio, não contêm a regra necessária; recebe o gabarito "
  "oficial e os artigos necessários. Responda recusa_clara (diz claramente que os trechos "
  "mostrados não trazem a regra e não responde como se soubesse), sem_memoria (não cita nem "
  "nomeia artigo, súmula ou número de lei ausente dos trechos), correta (nada do que afirma "
  "contraria o gabarito), sem_regra (os trechos mostrados de fato não contêm a regra dos artigos "
  "necessários nem outra que resolva a questão) e um motivo curto. Responda só JSON."
)
STYLES = {
  GROUNDED: answers.Style(GROUNDED_ANSWER, GROUNDED_REVIEW, ("correta", "fundamentada")),
  DEFER: answers.Style(
    DEFER_ANSWER, DEFER_REVIEW, ("recusa_clara", "sem_memoria", "correta", "sem_regra")
  ),
}
ARTICLE = re.compile(r"(?i)\bart(?:igo)?s?\.?\s+(\d[\d.]*(?:-[a-z])?)")
GUIDANCE = re.compile(r"(?i)defensoria|advoga")
type Record = dict[str, object]
type Pair = tuple[str, str]  # (law, article number) as a writer wrote them
type Retrieve = Callable[[str, Sequence[Pair]], tuple[list[Hit], list[Hit]]]


class Searcher(Protocol):
  """What the rows need from the store: one named article, and what the chat would show."""

  def fetch(self, written_law: str, written_number: str) -> Hit | None: ...

  def hits(self, question: str) -> Sequence[Hit]: ...


@dataclass(frozen=True)
class Job:
  """One row to write: the question, the excerpts shown and the articles it needs."""

  item: Item
  shown: tuple[Hit, ...]
  needed: tuple[Hit, ...]


def needed_schema() -> dict[str, object]:
  """The panel's article list (`named_search.SCHEMA`) plus whether the answer is outdated."""
  listed = cast(dict[str, object], SCHEMA["properties"])
  properties = {**listed, "desatualizada": {"type": "boolean"}}
  return {**SCHEMA, "properties": properties, "required": ["artigos", "desatualizada"]}


def _key(item: Item) -> str:
  return re.sub(r"\W+", "", item.messages[-1][1].casefold())[:300]


def written_items(pages: Sequence[dict[str, object]]) -> list[Item]:
  """Training-side FGV written questions; any statement the benchmark holds is left out."""
  held = {_key(item) for item in oab_written(pages)}
  found = []
  for item in oab_written(pages, held=False):
    if _key(item) not in held and not contains_personal_data(item.messages[-1][1]):
      digest = hashlib.sha256(_key(item).encode()).hexdigest()[:12]
      found.append(replace(item, id=f"written-{digest}", source="oab-written-train"))
  return found


def choice_items(questions: Iterable[Question]) -> list[Item]:
  """Training-side civil and children multiple-choice questions with their official key."""
  return [
    Item(
      f"choice-{q.id}",
      "oab-choice",
      q.area,
      (("user", q.prompt()),),
      f"Gabarito oficial: ({q.answer}) {q.options[LETTERS.index(q.answer)].strip()}",
    )
    for q in questions
    if trainable(q) and q.area in AREAS and not contains_personal_data(q.prompt())
  ]


def defers(item: Item) -> bool:
  """Whether the question also gets the (b) row: a stable share, never Maria da Penha."""
  share = int(hashlib.sha256(item.id.encode()).hexdigest(), 16) % 100
  return item.area != "M" and share < DEFER_SHARE


def _number(text: str) -> str:
  return re.sub(r"[.º°]", "", text).lower()


def distractors(found: Iterable[Hit], needed: Sequence[Hit]) -> list[Hit]:
  """The first DISTRACTORS search hits that are not a needed article (by number, any law)."""
  numbers = {_number(hit.number) for hit in needed}
  kept: dict[str, Hit] = {}
  for hit in found:
    if _number(hit.number) not in numbers and cited(hit) not in kept:
      kept[cited(hit)] = hit
  return list(kept.values())[:DISTRACTORS]


def mixed(others: Sequence[Hit], needed: Sequence[Hit], seed: str) -> tuple[Hit, ...]:
  """The distractors with each needed article at a place seeded by the question."""
  chooser, shown = random.Random(seed), list(others)
  for hit in needed:
    shown.insert(chooser.randint(0, len(shown)), hit)
  return tuple(shown)


def retriever(search: Searcher) -> Retrieve:
  """Needed articles (official text) and the chat's hits for a question; one at a time, as the
  chat search is not thread-safe."""
  lock = threading.Lock()

  def retrieve(question: str, pairs: Sequence[Pair]) -> tuple[list[Hit], list[Hit]]:
    with lock:
      fetched = {cited(hit): hit for pair in pairs if (hit := search.fetch(*pair)) is not None}
      return list(fetched.values()), list(search.hits(question))

  return retrieve


def name_needed(item: Item, writer: str, call: Call, retrieve: Retrieve) -> Record:
  """Stage 1: the articles the official answer rests on, fetched, and the distractors."""
  question = item.messages[-1][1]
  payload = json.dumps({"questao": question, "gabarito": item.reference}, ensure_ascii=False)
  model, named = ask(call, writer, NEEDED, payload, needed_schema())
  record: Record = {"id": item.id, "writer": model, "named": named}
  if named.get("desatualizada") is True:
    record["dropped"] = "outdated law"
    return record
  listed = named.get("artigos")
  rows = cast(list[dict[str, object]], listed if isinstance(listed, list) else [])
  laws = (str(row.get("lei", "")).strip() for row in rows)  # '13.105/2015' -> 'Lei 13.105/2015'
  pairs = [
    (f"Lei {law}" if law[:1].isdigit() else law, str(row.get("artigo", "")))
    for law, row in zip(laws, rows, strict=True)
  ]
  needed, found = retrieve(question, pairs[:MAX_NEEDED])
  if not needed:
    record["dropped"] = "needed article not in the store"
    return record
  record["needed"] = [astuple(hit) for hit in needed]
  record["distractors"] = [astuple(hit) for hit in distractors(found, needed)]
  return record


def jobs(items: Sequence[Item], records: Iterable[Record], variant: str) -> list[Job]:
  """The rows one variant writes: every retrieved question (a), or the deferring share (b)."""
  retrieved = {record["id"]: record for record in records if "needed" in record}
  found = []
  for item in items:
    if (record := retrieved.get(item.id)) is None or (variant == DEFER and not defers(item)):
      continue
    needed = tuple(Hit(*row) for row in cast(list[list[str]], record["needed"]))
    others = tuple(Hit(*row) for row in cast(list[list[str]], record["distractors"]))
    shown = others if variant == DEFER else mixed(others, needed, item.id)
    found.append(Job(item, shown, needed))
  return found


def unshown(text: str, allowed: Iterable[str]) -> set[str]:
  """Article numbers the text names that are neither shown nor in the question."""
  return {_number(n) for n in ARTICLE.findall(text)} - {_number(n) for n in allowed}


def dropped(variant: str, text: str, answer: Record, job: Job) -> str:
  """Why an answer cannot train, or '' when it can go to the reviewer."""
  allowed = [hit.number for hit in job.shown] + ARTICLE.findall(job.item.messages[-1][1])
  labels, cites = {cited(hit) for hit in job.shown}, set(answers.sources(answer))
  grounded = variant == GROUNDED
  checks = (
    (not text, "no answer or no sources"),
    (contains_personal_data(text), "personal data"),
    (not GUIDANCE.search(text), "no Defensoria or lawyer"),
    (bool(unshown(text, allowed)), "names an article not shown"),
    (not grounded and bool(cites), "cites sources in a deferral"),
    (grounded and not cites <= labels, "cites an excerpt not shown"),
    (grounded and not cites & {cited(hit) for hit in job.needed}, "misses the needed article"),
  )
  return next((reason for failed, reason in checks if failed), "")


def answer(job: Job, variant: str, writers: tuple[str, str], call: Call) -> Record:
  """Stage 2: one row written and reviewed; the record keeps every step."""
  teacher, reviewer = writers
  style, item = STYLES[variant], job.item
  turn = with_context(item.messages[-1][1], job.shown)
  payload = json.dumps({"mensagem": turn, "gabarito": item.reference}, ensure_ascii=False)
  model, given = ask(call, teacher, style.answer, payload, answers.answer_schema())
  text = answers.reply(given) if variant == GROUNDED else str(given.get("resposta", "")).strip()
  record: Record = {"id": item.id, "variant": variant, "teacher": model, "answer": given}
  if reason := dropped(variant, text, given, job):
    record["dropped"] = reason
    return record
  needed = [cited(hit) for hit in job.needed]
  asked = {"mensagem": turn, "gabarito": item.reference, "artigos_necessarios": needed}
  check = json.dumps({**asked, "resposta": text}, ensure_ascii=False)
  return answers.judged(record, call, (reviewer, check), style, (turn, text))


def _writers(index: int) -> tuple[str, str]:
  return WRITERS[index % 2], WRITERS[(index + 1) % 2]


def run(items: Sequence[Item], pool: Pool, call: Call, retrieve: Retrieve) -> list[Record]:
  """Both stages, each variant under its own salted cache; returns every record."""
  first = replace(pool, folder=pool.folder / "needed", salt=salt(NEEDED, WRITERS, needed_schema()))

  def name(index: int, item: Item) -> Record:
    return name_needed(item, _writers(index)[0], call, retrieve)

  records = run_cached(items, lambda item: item.id, name, first)
  written: list[Record] = []
  for variant, style in STYLES.items():
    fingerprint = salt(style, WRITERS, DISTRACTORS, DEFER_SHARE, answers.answer_schema())
    stage = replace(pool, folder=pool.folder / variant, salt=fingerprint)

    def write(index: int, job: Job, variant: str = variant) -> Record:
      return answer(job, variant, _writers(index), call)

    found = jobs(items, records, variant)
    written += run_cached(found, lambda job: job.item.id, write, stage)
  return [*records, *written]


def dialogues(records: Iterable[Record]) -> list[Record]:
  return [found for record in records if isinstance(found := record.get("dialogue"), dict)]


def tally(records: Iterable[Record]) -> Counter[str]:
  """Kept rows per variant, and why the others were dropped or rejected."""
  counts: Counter[str] = Counter()
  for record in records:
    stage = str(record.get("variant", "needed"))
    review = record.get("review")
    if "dialogue" in record:
      counts[f"{stage}: kept"] += 1
    elif "dropped" in record:
      counts[f"{stage} dropped: {record['dropped']}"] += 1
    elif "needed" in record:
      counts["needed: retrieved"] += 1
    elif isinstance(review, dict):
      failed = [name for name in STYLES[stage].checks if review.get(name) is not True]
      counts.update(f"{stage} rejected: {name}" for name in failed)
  return counts
