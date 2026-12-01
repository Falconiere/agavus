# Status dashboard

A local, read-only page that answers "where is everything at?" across the Agathe workstreams, so
the status never has to be asked for. It uses the Python standard library only, binds
`127.0.0.1` and writes no file of its own. It shells out to `git`, `tmux`, `fish` (with `curl`)
and `ssh`; the one write is `ssh` recording a new box's host key in `~/.ssh/known_hosts`
(`StrictHostKeyChecking=accept-new`).

## Run it

```sh
uv run python -m agavus.status              # http://127.0.0.1:7863
uv run python -m agavus.status --port 8000
```

The page polls `/api/status?fast=1` every 10 s (local sources: files, the store, `git` and
`tmux`) and the full `/api/status` every 60 s, because the two slow panels call the GPU provider
and the rented box. Any other path returns a JSON 404, and a failed request a JSON 500.

## Configuration

`AGAVUS_DATA_DIR` locates the store, and `AGAVUS_FLUENCY_DIR` locates the pt-BR fluency
workspace (see `.env.example`); relative values resolve from the repository root
(`agavus.status.api.sources_from`). The workspace lives outside this repo, so it has no
default: while it is unset the three fluency panels (Memorization, Candidates, Open items) each
report that `AGAVUS_FLUENCY_DIR` is not set, rather than guessing a path.

The slow panels need the owner's GPU Brasil setup from [gpu-brasil.md](gpu-brasil.md):
`GPUBRASIL_API_KEY` in the interactive `fish` shell, and the box's SSH key at
`~/.ssh/gpu_macmini`.

## Panels, in page order

| Panel | Source |
| --- | --- |
| GPU | `GET /api/instances` through the owner's `fish` key wrapper |
| Box log | only when exactly one instance is `running`: its SSH address from `GET /api/instances/name:<name>`, then `ssh` for `tail -n 25 /workspace/local/session.log` and `/workspace/disco.estado`; the last `=== stage` line is shown as the stage |
| Memorization | every `phase1/logs/memorization_*.json`, oldest first (by `generated_at`, else file time): verdict, cases, flagged counts and the recorded rule |
| Candidates | `phase0/registry.json` models and `round2` verdicts, `phase0/judge/judge_summary.json` judge means, and native-score coverage (rows with `score_1to5` per blind id) from `phase0/scores.csv` |
| Open items | unchecked `- [ ]` lines in `phase0/RUNLOG.md`: the total and the last 14 |
| Store | row counts of the nine tables in `<data_dir>/store/agathe.db` (read-only URI) plus the newest decision and transcript stamps |
| Repository | `git status --short --branch`, `git log --oneline -5` |
| Jobs | `tmux ls` session names (no tmux server is an empty list) |

## Honesty rules the collectors follow

These mirror the verdict conventions in [store.md](store.md) and the withdrawn claims in
[llm-lab.md](llm-lab.md) §1.

- A judge verdict is never shown as an owner-native one. Only a registry authority that *starts*
  with `user` counts as native, because the judge authority itself contains the word "native"
  ("cross-check; native authoritative") and a substring test silently misread it.
- A candidate's gate comes from its newest native verdict when one exists, otherwise from its
  newest verdict, and the row is labelled with that verdict's own source — `judge` when the
  authority names the judge, `other` when it names neither — so a cross-check number is never
  mistaken for a verdict of record. A candidate whose native coverage is incomplete shows
  `MISSING`, and one with no native verdict shows `NONE`.
- A memorization verdict only counts as current when its recorded rule contains `autojunk=False`
  (case-insensitive). Probes from before that fix under-measured overlap and render as `void`.
  The panel headlines the latest current verdict, or a banner when no probe is current.
- Every collector returns its own `error` instead of raising, so one broken source blanks one
  panel and never the page. In Candidates, one unreadable file is reported while the others
  still show.

## What it never shows

No API key, `disk_token`, SSH credential or raw provider JSON. The GPU panel keeps an allowlist
(`name`, `status`, `gpu_model_label`, `price_per_hour_brl`, `daily_stopped_brl`, `deleting`,
`error_message`) and drops connection details; the key stays in the owner's `fish` environment
and `curl` reads the header from stdin. Both provider calls are the read-only endpoints that
[gpu-brasil.md](gpu-brasil.md) lists as needing no approval. The instance name, host, port and
user are validated against strict patterns before they reach `ssh`, which is invoked as an
argument list. The page has no remote assets, so nothing leaves the machine except the two
read-only provider requests and the read-only `ssh` command.
