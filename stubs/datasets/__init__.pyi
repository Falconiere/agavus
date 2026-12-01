"""Narrow typed surface for the Agathe fine-tuning script (src/agavus/gpu/sft.py)."""

class Dataset:
  @classmethod
  def from_list(cls, mapping: list[dict[str, object]]) -> Dataset: ...
