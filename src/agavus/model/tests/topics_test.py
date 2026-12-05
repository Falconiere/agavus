"""Owner topics: variants keep the point but never the owner's wording nor a test question."""

from agavus.model.topics import variants

TOPIC: dict[str, object] = {"id": "revogar", "pergunta": "como revogar uma medida protetiva?"}


def test_variants_drop_the_owners_wording_and_test_questions_and_get_topic_ids() -> None:
  written = [
    "Como revogar uma medida protetiva?",  # the owner's own question: canary only
    "Fui acusado e tenho uma medida protetiva contra mim. Como peço ao juiz para revogar?",
    "Pedi a medida e quero retirar. Posso?",
    "  ",
    "Como faço para serem revogadas?",
  ]
  kept = variants(TOPIC, written, ["como fazer para serem revogadas?"])
  assert [row["id"] for row in kept] == ["topic-revogar-0", "topic-revogar-1"]
  assert kept[1]["question"] == "Pedi a medida e quero retirar. Posso?"
