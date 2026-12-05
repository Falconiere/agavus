# Unified store (Agathe umbrella)

**Authority:** user decision 2026-11-29 — one database covering assistant knowledge,
eval registry and run records; **Agathe** is the umbrella assistant brand (general
pt-BR conversation + the legal extractive mode as capabilities of one assistant).
Code lives in this repo (`src/agavus/store/`); the store file is
`<data_dir>/store/agathe.db` (private and gitignored).

## Live data and imported artifacts

The owner approved moving the live corpus, Planalto search index and active dialogue
journals into the local unified store on 2026-12-01. The unified database is private
and becomes authoritative for those records after verified cutover. The Mac mini mirrors SQLite and
the MacBook's committed LanceDB revisions to private RustFS continuously. Litestream follows the mini's SQLite WAL. The catalog, backup schedule and restore steps are
in [RustFS sync and recovery](rustfs.md). Public releases still stage their standalone model
artifact from public inputs.
The store reads the separate fluency workspace, raw captures and frozen experiment
artifacts without modifying them. Those artifacts retain their recorded hashes.

For an existing local data directory, run `uv run agavus migrate-store copy` and
`uv run agavus migrate-store check` while ingestion and other writers are idle.
Verify the application reads the new store before removing the two live source
files. The dialogue journal migration verifies each key and value within its original
namespace. [Dialogue journal cutover](store-journals.md)

## Lineage policy

Every Agathe artifact records its base honestly: conversational Agathe = Gemma base +
pt-BR style tuning; legal Agathe = the agavus from-scratch lineage. No artifact may
imply a lineage it does not have.

## What is stored

- `models`, `runs`, `run_models` — candidates with base/source/license, eval runs.
- `items`, `transcripts`, `scores` — the frozen pt-BR eval (42 + 2 English controls),
  blind transcripts, native-judge scores and flags.
- `verdicts` — gate math (authority `gate math on scores.csv`, computed from round-1
  scores), the owner's scoring summaries and LLM-judge cross-checks (raw per-item CSV
  pending). Each summary keeps the `authority` and `decided_at` of its `round2` entry in the
  export, so a judge cross-check is never recorded as a user score and the two coexist for
  one model. Owner-native summaries have an authority that *starts* with `user`; the judge
  authority itself mentions "native", so readers must test the prefix, not the substring.
  Every ingest deletes the model-level summary rows the export owns — gate math and any
  run-scoped verdict belong to their own writers and are left alone — and re-inserts the
  export's, so rewording an authority never leaves a stale twin.
- `decisions` — provenance ledger (substitutions, waivers, routing, naming), one current row
  per `subject`: ingest deletes each exported subject's rows and inserts the export's
  wording, so a reworded decision replaces the old one. Subjects the export no longer lists
  are kept; two export entries with the same subject keep only the last.
- `knowledge` — phase 3: read-only imports for the RAG track; each row must carry
  `origin_ref`, `license`, `lgpd_class` and pass a personal-data scan before landing.

## Ingest

Source: the pt-BR fluency workspace's `phase0/` folder (outside this repo; the folder
`AGAVUS_FLUENCY_DIR` names) exports `registry.json`
with its own `scripts/export_registry.py`. `agavus.store.ingest.ingest(workspace, data_dir)`
takes that `phase0/` path explicitly and reads the export plus `blind_map.json`,
`scores.csv` and `transcripts/` markdown. The export is the source of truth: models, items,
transcripts and scores are upserted (runs are inserted once), round-1 gate math is
recomputed, and summary verdicts and the exported decision
subjects are rebuilt (above), so a re-run is idempotent even after rewording. Re-run
anytime. Stdlib only — no lab/product imports.

Pilot distillation reports are indexed separately with
`agavus.store.distillation.index_report(data_dir, report)`. The importer reads the
self-contained JSON report without modifying it, validates its content-hash `run_id`,
and atomically records every accepted and filtered row in `distillation_rows`, linked
to its `runs` entry. Re-importing an unchanged report is a no-op; conflicting IDs fail
without partial rows. `index_student(data_dir, report, checkpoint)` then records each
immutable trained checkpoint by weights SHA-256 and links it through `run_models`;
multiple distinct students may share one report run.

## Phases

1. Registry (implemented): models/runs/items/transcripts/scores/verdicts/decisions.
2. DB-backed scoring surface (later): the eval page reads/writes the store.
3. Local research retrieval stores attributed passages and versioned vectors in this database.

## Search the local research index

The research index is an embedded **LanceDB** store at `<data_dir>/store/lancedb`, one table per
encoder (`passages` for e5, `passages-qwen3-embedding-0-6b` for Qwen3), selected by
`AGAVUS_RESEARCH_ENCODER` (`e5` or `qwen3`). Statute lookups are by meaning only over the curated statutes; the
full Planalto store (label `fonte:planalto`) joins only when the best curated match is far
(`FALLBACK_DISTANCE`, docs/evals.md). Other lookups are hybrid: LanceDB's BM25 full-text index
(Portuguese stemming, accents folded) fused with the vector search by reciprocal rank fusion.
All run after a SQL prefilter on the allowed kinds and label. Every row keeps its kind, citable origin,
credit, verbatim text, labels and vector; a changed source text raises a conflict.
`python -m agavus.retrieve.reindex current|statutes|dialogues|export-court|export-statutes|box-embed|import-box`
rebuilds the index from its sources (`dialogues` mirrors the dialogue pool's accepted legal
dialogues as `example` passages labelled `fonte:dialogue-pool`, removing revoked ones; the
lab collection job `data/lab/dialogue-collection/collect.py` runs it at start, after every
reviewed batch and at completion) (court decisions and statutes can be embedded on a rented GPU
through `box-embed` and merged back with `import-box`). Embedding is always a local model: nothing is
sent to an embedding API.

STF and STJ precedents on family law and domestic violence (súmulas, the STJ's Jurisprudência
em Teses, repetitive and general-repercussion themes, Informativo entries, decision summaries,
from the MIT-licensed Advocacia Aberta base; see [corpus/sources.md](corpus/sources.md)) are
`precedent` passages: `python -m agavus.model.precedents` embeds them, each cited by its
official URL, credited to the court and to the repository commit, and labelled
`fonte:advocacia-aberta`, `tipo:<kind>` and `tribunal:<stf|stj>`. `python -m
agavus.model.precedents "<pergunta>"` shows the closest ones. In the chat's excerpts a
precedent is labelled by its name (`[n] STJ, Súmula 536:`), never as an article, and only when
it is close to the question (`MAX_DISTANCE`).

Run `uv run python -m agavus.retrieve.research "Como funciona a guarda compartilhada?"`
to see the original statutory and publication passages with their citations. The command uses
the pinned multilingual E5 encoder. Each distinct passage text has one vector per encoder
revision. Each occurrence keeps its own citation and credit. An existing source coordinate
with changed content raises a conflict.

The local chat offers **Pesquisar no acervo** when its search service is available.
It returns numbered excerpts and source credits. The search runs without generating an answer.

Every document can carry labels in `rag_labels` (a document is a passage origin without its
`#page` suffix). The vocabulary is `assunto:` (subject, e.g. `assunto:ausencia-paterna`),
`area:`, `tipo:`, `fonte:`, `exame:` and, for the Maria da Penha debate, `perspectiva:`
(`protecao`, `neutra` or `defesa`) so the balance of sources stays visible. `--label
assunto:guarda` restricts a lookup to labelled documents; a label never widens the kinds a lookup
may read. Indexing labels FGV files, OAB questions and the private case automatically; owner PDFs
get labels with `python -m agavus.model.oab_cli add … --label …` or `label --file … --label …`.

Use `--kind statute` for official law, `--kind publication` for scholarship or
`--kind reference` for historical and encyclopedic references. Local review also supports
`asr-review`, `example` and `validation`. These collections stay outside the default lookup.
Validation material is reserved for evaluation. Automatic transcripts carry source timestamps.

The importer accepts a UTF-8 JSONL file through `--import-jsonl FILE`. Each line specifies
`kind`, `origin`, `text` and `credit`. Record the author or institution, license and edition
in the credit, and the page, article or timestamp in the origin. Import screened sources only.
The importer checks for residual personal data and commits each batch to the existing store.
Rerunning an interrupted import reuses completed vectors.

The private training collection uses a separate 64-dimensional latent semantic index in the
same database. Court records are screened for scope, secrecy and residual identifiers.
The basis is fitted on the training partition. Reserved cases stay out of training selection.
Private web records share that basis. The default legal and publication lookup cannot read
either collection. Counts are reported as documents and E5 entries as passages.
