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

Text insertion updates the FTS5 index `texts_fts`. BM25 weights the public reference
and popular statute names alongside the text. The `embeddings` table stores float32
vectors keyed by chunk identifier and encoder version. `agavus embed` indexes articles
in chunks of up to 120 words. [Corpus schema and indexes](../../src/agavus/corpus/db.py)

Input records use deterministic identifiers. Re-running labeling updates the derived
labels separately. A source can change or cease to be publicly available, so retain
the original private evidence and its provenance when reproducibility matters.
[Ingestion](ingestion.md) · [Privacy](privacy.md)
