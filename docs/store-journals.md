# Dialogue journals in the unified store

Agathe's dialogue runner stores journal entries in `journal_records` inside
`data/store/agathe.db`. The primary key is `(namespace, id)`. A namespace is the POSIX path
of the former journal folder relative to `data/lab/dialogues`; the root journal is `.`. This
keeps identical cache keys from separate runs independent.

Values remain opaque text. The cutover does not parse or rewrite manifests, suite hashes,
transcripts, judge replies, results or exported evidence, so their existing schemas and exact
hash strings are preserved. Files such as `active.json`, reports, evidence JSONL and frozen
search indexes remain external artifacts.

While a legacy journal still exists, the runtime checks its row count and logical SHA-256
against `journal_sources` at Journal startup and immediately before a write. A missing or stale
migration stops the run instead of silently splitting records across two databases. Once the
verified sources are retired, normal reads and writes do not hash a legacy file.

## Source classification

The migration admits only files named `dialogues.sqlite` below `data/lab/dialogues` whose
only application table is `records(id TEXT PRIMARY KEY, value TEXT NOT NULL)`. It excludes
`data/lab/dialogues/revisions/`, whose databases are historical read-only snapshots.

These databases remain separate and must not be removed by this cutover:

- `data/lab/dialogues/reserved-search/planalto.db` and
  `reserved-search/processed/corpus.db`: immutable reserved-exam search snapshots. Only their
  `reserved-search/dialogues.sqlite` hash ledger is migrated.
- `data/experiments/learned/**/experiment.db`: append-only learned-classifier experiment state.
- `data/experiments/learned/**/checkpoint.db`: learned-classifier checkpoint metadata.
- `data/lab/dialogues/revisions/**/*.sqlite`: named historical probes and reference snapshots.

## Cutover

Stop dialogue evaluation/training workers before the cutover so an old process cannot append to
a source after verification. The status dashboard is read-only and does not block migration.

```sh
uv run python -m agavus.store.journals plan data
uv run python -m agavus.store.journals migrate data
uv run python -m agavus.store.journals verify data
```

`plan` prints every exact eligible source, namespace and row count. `migrate` copies rows in one
target transaction and never writes a source. Existing equal rows make it idempotent; an unequal
value at the same `(namespace, id)` aborts as a collision. `verify` compares every source row,
count and logical SHA-256 with `journal_records` and `journal_sources`.

Only after `verify` succeeds may the listed source `dialogues.sqlite` files be retired. Keep the
files classified as separate snapshots or experiments above. The per-key `dialogues.*.lock`
files contain no journal records; they are disposable only when no dialogue worker is running.
