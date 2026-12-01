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
`AGAVUS_FLUENCY_DIR` names for the [status dashboard](status.md)) exports `registry.json`
with its own `scripts/export_registry.py`. `agavus.store.ingest.ingest(workspace, data_dir)`
takes that `phase0/` path explicitly and reads the export plus `blind_map.json`,
`scores.csv` and `transcripts/` markdown. The export is the source of truth: models, items,
transcripts and scores are upserted (runs are inserted once), round-1 gate math is
recomputed, and summary verdicts and the exported decision
subjects are rebuilt (above), so a re-run is idempotent even after rewording. Re-run
anytime. Stdlib only — no lab/product imports.

## Phases

1. Registry (implemented): models/runs/items/transcripts/scores/verdicts/decisions.
2. DB-backed scoring surface (later): the eval page reads/writes the store.
3. Knowledge import for RAG (later): provenance + license + LGPD scan mandatory.
