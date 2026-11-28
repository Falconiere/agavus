"""Build isolated dialogue SFT data and verified passage labels without using exam families."""

from collections.abc import Sequence
from pathlib import Path

from agavus.model.dialogues.candidate import (
  ACTIONS,
  NO,
  YES,
  action_question,
  dialogue_query,
  selection_question,
)
from agavus.model.dialogues.evidence import Statutes
from agavus.model.dialogues.scenarios import FAMILY_LAW, PROTECTION, Scenario, Turn
from agavus.model.law_search import Hit
from agavus.model.sft import SFT_DIR, Conversation, load_conversations, save_conversations
from agavus.model.sft_context import cited, question_of

LICENSE = "Autoria sintética do laboratório; legislação pública do Planalto"
# Each authored row repeats at most this often: ~850 copies made the model recite them.
MAX_COPIES = 4
# Every this-many-th teacher everyday dialogue is held out for checkpoint selection.
EVERYDAY_DEV_EVERY = 20

CONTRASTS = {
  f"{FAMILY_LAW}, art. 1.701": (
    ("Art. 1.701.", "Que parte menciona dar hospedagem e sustento a quem recebe alimentos?"),
    ("Parágrafo único.", "Quem pode fixar a forma de cumprimento da prestação de alimentos?"),
  ),
  f"{PROTECTION}, art. 26": (
    ("I - requisitar", "Qual inciso diz quais serviços o Ministério Público pode requisitar?"),
    ("II - fiscalizar", "Onde está a atribuição de fiscalizar os estabelecimentos de atendimento?"),
    ("III - cadastrar", "Qual inciso manda cadastrar os casos de violência doméstica e familiar?"),
  ),
}


def paragraph_contrasts(hit: Hit, prompts: Sequence[tuple[str, str]]) -> list[Conversation]:
  """Use authored, mutually exclusive questions and their verified spans in a training article."""
  starts = [hit.text.index(anchor) for anchor, _ in prompts]
  if starts != sorted(set(starts)):
    raise ValueError("training passage anchors must be distinct and ordered")
  rows = []
  for i, (_, question) in enumerate(prompts):
    for j, (start, end) in enumerate(zip(starts, [*starts[1:], len(hit.text)], strict=True)):
      text = hit.text[start:end].rstrip()
      prompt = selection_question(question, f"{cited(hit)}: {text}")
      ref = f"{hit.origin_ref} · {start}:{start + len(text)}"
      rows.append(
        Conversation(
          (("user", prompt), ("assistant", YES if i == j else NO)),
          "synthetic:passage",
          ref,
          LICENSE,
        )
      )
  return rows


def teaching_examples(
  case: Scenario, laws: Statutes, distractors: Sequence[Turn]
) -> list[Conversation]:
  if case.split not in ("train", "dev"):
    raise ValueError("reserved scenarios cannot enter SFT")
  pairs = []
  turns: list[tuple[str, str]] = []
  for i, turn in enumerate(case.turns):
    answer = laws.exemplar(turn)
    query = dialogue_query(turns, turn.user)
    if turn.action in ACTIONS:
      pairs.append(
        Conversation(
          (("user", action_question(query)), ("assistant", ACTIONS[turn.action])),
          "synthetic:action",
          f"{case.id}/{i}",
          LICENSE,
        )
      )
    turns += [("user", turn.user), ("assistant", answer)]
    if turn.action != "citar":
      continue
    other = next(
      (t for t in distractors if t.ref and t.ref.partition(",")[0] != turn.ref.partition(",")[0]),
      None,
    )
    if not other:
      continue
    for item, label in ((turn, YES), (other, NO)):
      hit = laws.articles[item.ref]
      passage = laws.exemplar(item).partition("\n\nFonte: ")[0]
      text = selection_question(query, f"{cited(hit)}: {passage}")
      pairs.append(
        Conversation(
          (("user", text), ("assistant", label)),
          "synthetic:passage",
          f"{case.id}/{i} · {hit.origin_ref}",
          LICENSE,
        )
      )
  return [Conversation(tuple(turns), "synthetic:dialogue", case.id, LICENSE), *pairs]


def mixed(
  legacy: Sequence[Conversation],
  authored: Sequence[Conversation],
  everyday: Sequence[Conversation] = (),
) -> list[Conversation]:
  """Legacy and everyday rows once; authored rows up to MAX_COPIES times toward equal weight."""
  copies = min(MAX_COPIES, max(1, round(len(legacy) / max(1, len(authored)))))
  return [*legacy, *everyday, *(copies * list(authored))]


def prepare(
  cases: Sequence[Scenario],
  laws: Statutes,
  data: Path,
  folder: Path,
  everyday: Sequence[Conversation] = (),
) -> dict[str, int]:
  """All legacy cases are article-level. Verified spans are used only in authored supervision.

  Teacher `everyday` dialogues join training, except every EVERYDAY_DEV_EVERY-th one, which
  joins development; any that repeats a reserved prompt is dropped.
  """
  reserved = {
    laws.articles[t.ref].origin_ref for c in cases if c.split != "train" for t in c.turns if t.ref
  }
  prompts = {t.user.casefold() for c in cases if c.split != "train" for t in c.turns}

  def unseen(conversation: Conversation) -> bool:
    return all(
      question_of(text).casefold() not in prompts
      for role, text in conversation.turns
      if role == "user"
    )

  legacy = [
    c
    for c in load_conversations(data / SFT_DIR / "context-train.jsonl")
    if c.origin_ref not in reserved and unseen(c)
  ]
  daily = [c for c in everyday if unseen(c)]
  held = daily[::EVERYDAY_DEV_EVERY]
  trained = [c for i, c in enumerate(daily) if i % EVERYDAY_DEV_EVERY]
  report = {"legacy_article": len(legacy), "everyday_teacher": len(daily)}
  for split in ("train", "dev"):
    subset = [c for c in cases if c.split == split]
    topics = [t for c in subset for t in c.turns if t.ref]
    examples = [row for c in subset for row in teaching_examples(c, laws, topics)]
    if split == "train":
      training_refs = {turn.ref for turn in topics}
      for ref, prompts_for_article in CONTRASTS.items():
        if ref not in training_refs or laws.articles[ref].origin_ref in reserved:
          raise ValueError(f"paragraph contrast requires an exclusively training article: {ref}")
        examples.extend(paragraph_contrasts(laws.articles[ref], prompts_for_article))
    report[split] = len(examples)
    examples = mixed(legacy, examples, trained) if split == "train" else [*examples, *held]
    save_conversations(folder / f"{split}.jsonl", examples)
  return report
