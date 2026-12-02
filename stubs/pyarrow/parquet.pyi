"""Narrow typed surface for reading the GPU vector parquet (agavus.retrieve.reindex)."""

from pathlib import Path

from pyarrow import Table

def read_table(source: str | Path) -> Table: ...
