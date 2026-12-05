# Private corpus and model storage

The configured `AGAVUS_DATA_DIR` defaults to `data/`. The store host backs up this entire private
directory to the owner's self-hosted RustFS bucket. [Backup and restore](../rustfs.md)

| Path relative to the data directory | Contents |
| --- | --- |
| `raw/<source>/<run>/` | Source payloads. The corresponding request metadata is recorded in the corpus database. |
| `models/models.db` | Document classifier vocabulary, weights, classes, temperatures and training reports. The question router caches its fitted parameters by fingerprint. |
| `models/encoder/` | Pinned ONNX encoder and tokenizer for CPU question routing and statute retrieval. |
| `experiments/` | Isolated private research evidence, snapshots and reports. |
| `store/agathe.db` | Live corpus, derived labels, raw references, watermarks, Planalto search, dialogue journals and the pt-BR evaluation registry ([store](../store.md)). |
| `store/lancedb/` | Retrieval by meaning: passages with their embeddings, one table per encoder (`passages-qwen3-embedding-0-6b` on the MacBook, about 691,000 rows on 2026-12-05), searched by vector or hybrid vector and keyword. [Research store](../../src/agavus/retrieve/research.py) |

Text insertion updates the FTS5 index `texts_fts`. BM25 weights the public reference
and popular statute names alongside the text. The `embeddings` table stores float32
vectors keyed by chunk identifier and encoder version. `agavus embed` indexes articles
in chunks of up to 120 words. [Corpus schema and indexes](../../src/agavus/corpus/db.py)

Input records use deterministic identifiers. Re-running labeling updates the derived
labels separately. A source can change or cease to be publicly available, so retain
the original private evidence and its provenance when reproducibility matters.
[Ingestion](ingestion.md) · [Privacy](privacy.md)

## Why two stores

SQLite is the corpus's source of truth and LanceDB serves retrieval (owner decision,
2026-12-05; Jev agreed). Ingestion needs what SQLite does well: transactions, unique
identifiers so a rerun never duplicates or half-writes, many small writes (run audit,
watermarks, labels, the review queue), exact lookups by `origin_ref` and FTS5 BM25. LanceDB
has no multi-table transactions or unique keys, and frequent small appends leave fragments
and new table versions. It does what SQLite does not: vector and hybrid search over hundreds
of thousands of passages in columnar, versioned tables that sync to object storage. A later
step may move read-only lookups, mainly the official article text, into LanceDB, so that the
chat's whole retrieval lives in one store mirrored to RustFS while SQLite stays the ingestion
record.
