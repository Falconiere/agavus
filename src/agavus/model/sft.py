"""Chat tuning (SFT) for Agathe: conversations in turn format, loss on answers only.

A conversation is rendered as `<|user|>question<|end|><|assistant|>answer<|end|>` per pair
(docs/llm-lab.md §9.5). Tuning scores only the assistant's answer tokens and their closing
end token, so the model learns to answer, not to write questions.
"""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import batched
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch import Tensor
from torch.nn.functional import cross_entropy

from agavus.model.agathe import END_ID, EVAL_BATCH, AgatheModel
from agavus.model.federal import save_bytes
from agavus.model.tokenizer import ASSISTANT, END, USER, encode
from agavus.model.training import IGNORED, DescentOptions, History, descend, mean_surprise

ROLES = {"user": USER, "assistant": ASSISTANT}
# The training loss is checked on at most this many conversations, and so is held-out.
CHECK_CONVERSATIONS = 256


SFT_DIR = Path("lab") / "sft"


@dataclass(frozen=True)
class Conversation:
  """Turns as (role, text), with where they came from and under which license."""

  turns: tuple[tuple[str, str], ...]
  source: str
  origin_ref: str
  license: str

  def __post_init__(self) -> None:
    """Refuse unknown roles and conversations without provenance."""
    if any(role not in ROLES for role, _ in self.turns):
      raise ValueError(f"roles must be one of {sorted(ROLES)}")
    if not self.origin_ref or not self.license:
      raise ValueError("every conversation needs an origin_ref and a license")


@dataclass(frozen=True)
class TuneConfig:
  """How chat tuning trains: a lower rate than pretraining keeps what the model knows."""

  rate: float = 1e-4
  weight_decay: float = 0.1
  batch: int = 16
  check_every: int = 100
  log_every: int = 0
  seed: int = 0


@dataclass(frozen=True)
class TuneRun:
  """One SFT pass, its held-out set and optional live-step observer."""

  steps: int | None
  held_out: Sequence[Conversation]
  observe: Callable[[tuple[int, int]], None] | None = None


def render_turns(turns: Sequence[tuple[str, str]]) -> str:
  """Each turn as its role token, its text and an end token."""
  return "".join(f"{ROLES[role]}{text}{END}" for role, text in turns)


def prompt(user_text: str) -> str:
  """What the chat sends for a question: the user turn, then the assistant's role token."""
  return f"{USER}{user_text}{END}{ASSISTANT}"


def encode_conversation(
  tokenizer: Tokenizer, conversation: Conversation
) -> tuple[list[int], list[bool]]:
  """Ids of the rendered text, and True exactly on answer tokens and each answer's end."""
  ids: list[int] = []
  mask: list[bool] = []
  for role, text in conversation.turns:
    answer = role == "assistant"
    for piece, scored in ((ROLES[role], False), (text, answer), (END, answer)):
      found = encode(tokenizer, piece)
      ids.extend(found)
      mask.extend([scored] * len(found))
  return ids, mask


def rows(
  tokenizer: Tokenizer,
  conversations: Sequence[Conversation],
  context: int,
  *,
  keep_answer: bool = False,
) -> tuple[Tensor, Tensor]:
  """Inputs and next-token targets, one row each, IGNORED wherever the next token isn't masked.

  Each row starts with the end token, as the chat's window does; long conversations are cut
  at `context`, and rows are padded to the longest with end tokens that are never scored.
  """
  cut = []
  for conversation in conversations:
    ids, mask = encode_conversation(tokenizer, conversation)
    offset = 0
    if keep_answer and not any(mask[:context]) and any(mask):
      # Keep the end of a long prompt and the beginning of the actual answer.
      offset = max(0, mask.index(True) - context // 2)
    window = slice(offset, offset + context)
    cut.append(([END_ID, *ids[window]], [False, *mask[window]]))
  width = max((len(ids) for ids, _ in cut), default=1)
  inputs: list[list[int]] = []
  targets: list[list[int]] = []
  for ids, mask in cut:
    answers = [token if scored else IGNORED for token, scored in zip(ids, mask, strict=True)]
    padding = width - len(ids)
    inputs.append(ids[:-1] + [END_ID] * padding)
    targets.append(answers[1:] + [IGNORED] * padding)
  return torch.tensor(inputs), torch.tensor(targets)


def masked_loss(
  model: AgatheModel, tokenizer: Tokenizer, conversations: Sequence[Conversation]
) -> float:
  """Mean nats per answer token over `conversations`."""
  total, count = 0.0, 0
  device = model.config.device
  for start in range(0, len(conversations), EVAL_BATCH):
    inputs, targets = rows(
      tokenizer, conversations[start : start + EVAL_BATCH], model.config.context
    )
    scored = int((targets != IGNORED).sum())
    if scored:
      batch = model.eval_rows()
      mean = mean_surprise(lambda ids: model.scores(ids.to(device)), inputs, targets, batch)
      # Weighted by answer tokens, so the result is the mean per token across blocks.
      total, count = total + mean * scored, count + scored
  return total / max(1, count)


def _sample(conversations: Sequence[Conversation]) -> Sequence[Conversation]:
  """Evenly spaced conversations, at most CHECK_CONVERSATIONS of them."""
  return conversations[:: max(1, -(-len(conversations) // CHECK_CONVERSATIONS))]


def tune(
  model: AgatheModel,
  conversations: Sequence[Conversation],
  settings: TuneConfig,
  run: TuneRun,
) -> tuple[AgatheModel, History]:
  """Fine-tune `model` in place on answers; history is (step, train, held-out) masked loss.

  With steps=None, visit every row once in seed order, including the final partial batch.
  With `held_out`, the weights end as they were at the check with the lowest held-out loss.
  """
  if not conversations:
    raise ValueError("no conversations to tune on")
  if settings.batch < 1:
    raise ValueError("batch size must be positive")
  tokenizer, device, context = model.tokenizer, model.config.device, model.config.context
  # Dropout draws from the global generator.
  torch.manual_seed(settings.seed)
  one_pass = run.steps is None
  permutation: list[int] = []
  if one_pass:
    shuffle = torch.Generator().manual_seed(settings.seed)
    permutation = torch.randperm(len(conversations), generator=shuffle).tolist()
  batches = batched(permutation, settings.batch)
  updates = len(range(0, len(conversations), settings.batch)) if run.steps is None else run.steps

  def mistake(generator: torch.Generator) -> Tensor:
    picks = (
      next(batches)
      if one_pass
      else torch.randint(len(conversations), (settings.batch,), generator=generator).tolist()
    )
    inputs, targets = rows(
      tokenizer, [conversations[pick] for pick in picks], context, keep_answer=one_pass
    )
    scores = model.learning_scores(inputs.to(device))
    targets = targets.to(device).flatten()
    total = cross_entropy(scores.flatten(0, 1), targets, ignore_index=IGNORED, reduction="sum")
    # A batch without answer tokens contributes nothing instead of dividing by zero.
    return total / max(1, int((targets != IGNORED).sum()))

  fixed, watched = _sample(conversations), _sample(run.held_out)
  best: list[Tensor] = []
  lowest = float("inf")

  def check() -> tuple[float, float]:
    nonlocal lowest
    found = masked_loss(model, tokenizer, fixed), masked_loss(model, tokenizer, watched)
    if found[1] < lowest:
      lowest = found[1]
      best[:] = [weight.detach().to("cpu", copy=True) for weight in model.parameters()]
    return found

  history = descend(
    model.parameters(),
    mistake,
    settings,
    DescentOptions(updates, check if run.held_out else None, run.observe),
  )
  if not best:
    return model, history
  if updates % settings.check_every:
    history.append((updates, *check()))
  if history[-1][2] > lowest:
    with torch.no_grad():
      for weight, kept in zip(model.parameters(), best, strict=True):
        weight.copy_(kept.to(weight.device))
  return model, history


def conversation_bytes(conversations: Sequence[Conversation]) -> bytes:
  """Encode all SFT fields as UTF-8 JSON lines in training order."""
  lines = [
    json.dumps(
      {
        "turns": [list(turn) for turn in conversation.turns],
        "source": conversation.source,
        "origin_ref": conversation.origin_ref,
        "license": conversation.license,
      },
      ensure_ascii=False,
    )
    + "\n"
    for conversation in conversations
  ]
  return "".join(lines).encode()


def save_conversations(path: Path, conversations: Sequence[Conversation]) -> None:
  """One JSON object per line with every field, written whole or not at all."""
  save_bytes(path, conversation_bytes(conversations))


def _text(row: dict[str, object], key: str) -> str:
  """A string field, refused otherwise."""
  found = row[key]
  if not isinstance(found, str):
    raise ValueError(f"{key} must be text")
  return found


def load_conversations(path: Path) -> list[Conversation]:
  """Conversations saved by `save_conversations`; malformed lines raise ValueError."""
  found: list[Conversation] = []
  for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
    if not line:
      continue
    try:
      row = json.loads(line)
      turns = tuple((role, text) for role, text in row["turns"])
      if not all(isinstance(part, str) for turn in turns for part in turn):
        raise ValueError("turns must be (role, text) text pairs")
      fields = (_text(row, key) for key in ("source", "origin_ref", "license"))
      found.append(Conversation(turns, *fields))
    except (KeyError, TypeError, ValueError) as error:
      raise ValueError(f"{path}:{number}: {error}") from error
  return found
