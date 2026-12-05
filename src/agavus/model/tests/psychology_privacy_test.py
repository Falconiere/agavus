"""Study passages lose contact details before the store or training sees them."""

import json
from pathlib import Path

from agavus.model.psychology import PASSAGES, _passages


def test_contact_details_are_blanked_before_use(tmp_path: Path) -> None:
  rows = [
    {
      "slug": "a",
      "n": 0,
      "label": "A (2024). T",
      "url": "u",
      "year": 2024,
      "grade": "A",
      "text": "Correspondência: autora@example.org. As crianças sofrem com o conflito.",
    },
  ]
  (tmp_path / PASSAGES).parent.mkdir(parents=True)
  (tmp_path / PASSAGES).write_text("".join(json.dumps(r) + "\n" for r in rows))
  kept = _passages(tmp_path)
  assert len(kept) == 1 and "@" not in str(kept[0]["text"])
  assert "As crianças sofrem com o conflito." in str(kept[0]["text"])
