"""Scoring with thinking on: the thought is split from the answer the judges see."""

from agavus.gpu.answer import split_thought


def test_the_thought_is_split_from_the_answer() -> None:
  reply = "<|channel>thought\nQuestão: contato.\nDecisão: responder\n<channel|>Sim, descumpre."
  assert split_thought(reply) == ("Questão: contato.\nDecisão: responder", "Sim, descumpre.")


def test_a_reply_without_thinking_is_all_answer() -> None:
  assert split_thought("  Sim, descumpre. ") == ("", "Sim, descumpre.")


def test_a_reply_cut_inside_its_thought_has_no_answer() -> None:
  assert split_thought("<|channel>thought\nQuestão: contato") == ("Questão: contato", "")
