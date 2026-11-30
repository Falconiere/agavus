# Unified store (Agathe umbrella)

**Authority:** user decision 2026-11-29 — one database covering assistant knowledge,
eval registry and run records; **Agathe** is the umbrella assistant brand (general
pt-BR conversation + the legal extractive mode as capabilities of one assistant).
Code lives in this repo (`src/agavus/store/`); the store file is
`<data_dir>/store/agathe.db` (gitignored, rebuildable — never in git, like the corpus).

## Import/attach invariant (Jev import_attach 0.85 vs migrate 0.01)

The store **imports/indexes external artifacts read-only**. It never writes to the
agavus corpus layer (`corpus.db`, `search.db`, raw payloads, bundles, run records) nor
to the source workspaces it imports from. agavus remains source of truth for its
corpus; the legal mode keeps being served by `agavus.server` once its SHA-256 serving
blocker clears. Migrating the corpus into this store is forbidden: it would re-hash
training inputs and deepen the blocker.

## Lineage policy

Every Agathe artifact records its base honestly: conversational Agathe = Gemma base +
pt-BR style tuning; legal Agathe = the agavus from-scratch lineage. No artifact may
imply a lineage it does not have.

## What is stored

- `models`, `runs`, `run_models` — candidates with base/source/license, eval runs.
- `items`, `transcripts`, `scores` — the frozen pt-BR eval (42 + 2 English controls),
  blind transcripts, native-judge scores and flags.
- `verdicts` — gate math (authority: computed), user scoring summaries and LLM-judge
  cross-checks (both authority-labeled; raw per-item CSV pending). A judge verdict is never
  recorded as a user score: `ingest` replaces rows by model **and** authority, so the two
  coexist and re-ingesting stays idempotent.
- `decisions` — provenance ledger (substitutions, waivers, routing, naming).
- `knowledge` — phase 3: read-only imports for the RAG track; each row must carry
  `origin_ref`, `license`, `lgpd_class` and pass a personal-data scan before landing.

## Ingest

Source: `/Volumes/Projects/ptbr-fluency/phase0/` exports `registry.json`
(`scripts/export_registry.py`); `agavus.store.ingest.ingest(workspace, data_dir)`
reads that export plus `blind_map.json`, `scores.csv` and transcript markdown.
Idempotent (upserts); re-run anytime. Stdlib only — no lab/product imports.

## Phases

1. Registry (implemented): models/runs/items/transcripts/scores/verdicts/decisions.
2. DB-backed scoring surface (later): the eval page reads/writes the store.
3. Knowledge import for RAG (later): provenance + license + LGPD scan mandatory.
