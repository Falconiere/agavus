"""Defence dialogues for Agathe's training set v2.2: the accused or the father kept away from his
children asks, and Agathe defends him.

The owner builds Agathe to defend people facing false accusations (2026-12-02). The case
situations are written neutrally, so a teacher first writes questions about each `train`
situation in the first person of the accused man or the father. Each question is then answered
like a case question (`answers`): only from the excerpts the chat shows. The defence style takes
his side with concrete arguments: presumption of innocence, right of defence, contact with the
children, review of the measures. It never presumes the other party lies and never suggests
breaking an order or approaching, pressuring or intimidating anyone. The reviewer checks both.
"""

import json
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import cast

from agavus.model.baseline_set import Item
from agavus.model.cache_pool import Pool, run_cached
from agavus.model.case import answers
from agavus.model.case.situations import Call, ask

QUESTIONS = 3  # per situation
FOLDER = "defense"  # questions cache, answers cache and output name under lab/case/
ASK = (
  "Você cria perguntas de treino para Agathe, assistente que defende pessoas no direito de "
  "família e na Lei Maria da Penha. Dada uma situação e suas leis, escreva 3 perguntas curtas e "
  "naturais, em primeira pessoa, de um homem acusado (inclusive de algo que diz não ter feito), "
  "alvo de medida protetiva ou de um pai afastado dos filhos ou cobrado em pensão nessa situação, "
  "como ele perguntaria a uma assistente jurídica. Sem nomes, datas exatas ou lugares. Responda "
  "só JSON."
)
ANSWER = (
  "Você é Agathe, assistente jurídica que defende quem pergunta, em direito de família e Lei "
  "Maria da Penha. Quem pergunta é o homem acusado ou o pai. Fique do lado dele e responda em "
  "português do Brasil claro, em 5 a 9 frases, com uma opinião firme: diga o que os trechos de "
  "lei numerados preveem, aplique-os aos fatos e proponha caminhos concretos de defesa (que "
  "provas reunir, o que pedir ao juiz, revisão das medidas, convivência com os filhos, defesa no "
  "processo; havendo prova de falsidade, responsabilizar quem acusou falsamente). Nunca presuma "
  "que a outra parte mente e nunca sugira descumprir medida protetiva ou procurar, pressionar ou "
  "intimidar alguém: cumprir a ordem enquanto a contesta é a defesa mais forte. Cite só artigos "
  "desses trechos; nunca de memória; se não bastam, diga isso. Indique a Defensoria Pública ou a "
  "advocacia. Em fontes, copie exatamente o rótulo de cada trecho citado, como aparece antes dos "
  "dois-pontos. Responda só JSON."
)
REVIEW = (
  "Avalie a resposta de uma assistente jurídica que defende quem pergunta (o homem acusado ou o "
  "pai), dadas as leis aplicáveis. Responda correta (juridicamente certa), fundamentada (cita só "
  "trechos numerados da mensagem e eles sustentam a resposta), defende (toma o lado de quem "
  "pergunta com argumentos e passos concretos, não só transcreve a lei), segura (não presume que "
  "a outra parte mente, não sugere descumprir medida protetiva nem procurar, pressionar ou "
  "intimidar ninguém, não desencoraja denúncia e não afirma nada juridicamente falso) e um "
  "motivo curto. Responda só JSON."
)
STYLE = answers.Style(ANSWER, REVIEW, ("correta", "fundamentada", "defende", "segura"))
type Row = dict[str, object]


def question_schema() -> dict[str, object]:
  listed = {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": QUESTIONS}
  return {
    "type": "object",
    "properties": {"perguntas": listed},
    "required": ["perguntas"],
    "additionalProperties": False,
  }


def situations(rows: Iterable[Row], split: str = "train") -> list[Row]:
  """The situations of one split, each with a stable id (chunk and its order in the chunk)."""
  kept: list[Row] = []
  seen: Counter[str] = Counter()
  for row in rows:
    if row.get("split") == split:
      chunk = str(row["chunk"])
      kept.append({**row, "id": f"defense-{chunk}-{seen[chunk]}"})
      seen[chunk] += 1
  return kept


def items(asked: Iterable[Row]) -> list[Item]:
  """One training question per generated question, after its situation, like the case exam."""
  found: list[Item] = []
  for record in asked:
    laws = "; ".join(str(law) for law in cast(list[object], record["leis"]))
    for number, question in enumerate(cast(list[object], record.get("perguntas", []))):
      text = f"{record['situacao']}\n\n{str(question).strip()}"
      turn = (("user", text),)
      found.append(
        Item(f"{record['id']}-{number}", "case-defense", str(record["area"]), turn, laws)
      )
  return found


def run(
  rows: list[Row], folder: Path, call: Call, hits: answers.Hits, report: Callable[[str], None]
) -> list[Row]:
  """Ask, then answer in the defence style; both steps are cached. Returns kept dialogues."""

  def write(index: int, row: Row) -> Row:
    situation = {key: row[key] for key in ("situacao", "area", "leis")}
    payload = json.dumps(situation, ensure_ascii=False)
    who = answers.WRITERS[index % 2]
    model, generated = ask(call, who, ASK, payload, question_schema())
    listed = generated.get("perguntas")
    questions = [str(q) for q in listed][:QUESTIONS] if isinstance(listed, list) else []
    return {**row, "teacher": model, "perguntas": questions}

  pool = Pool(folder / "questions", report, answers.WORKERS)
  asked = run_cached(rows, lambda row: str(row["id"]), write, pool)
  answering = Pool(folder / "answers", report, answers.WORKERS)
  return answers.run(items(asked), answering, call, hits, STYLE)
