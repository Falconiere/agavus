# Status dashboard

A local, read-only page that answers "where is everything at?" across the Agathe workstreams, so
the status never has to be asked for. Standard library only: it writes nothing and binds
`127.0.0.1`.

## Run it

```sh
uv run python -m agavus.status              # http://127.0.0.1:7863
uv run python -m agavus.status --port 8000
```

The page polls `/api/status?fast=1` every 10 s (local files only) and the full `/api/status`
every 60 s, because the two slow panels shell out to the GPU provider and to the rented box.

## Panels, in page order

| Panel | Source |
| --- | --- |
| GPU | `GET /api/instances` through the owner's `fish` key wrapper |
| Box log | `ssh` tail of `/workspace/local/session.log` on the one running instance |
| Memorization | every `phase1/logs/memorization_*.json` verdict, oldest first |
| Candidates | `phase0/registry.json` + `judge/judge_summary.json` + `scores.csv` |
| Open items | unchecked `- [ ]` lines in `phase0/RUNLOG.md` |
| Store | row counts of `<data_dir>/store/agathe.db` (read-only URI) |
| Repository | `git status --short --branch`, `git log --oneline -5` |
| Jobs | `tmux ls` |

The fluency panels need `AGAVUS_FLUENCY_DIR` (see `.env.example`); without it they report that
the workspace is unset rather than guessing a path.

## Honesty rules the collectors follow

- A judge verdict is never shown as an owner-native one. Only a registry authority that *starts*
  with `user` counts as native, because the judge authority itself contains the word "native"
  ("cross-check; native authoritative") and a substring test silently misread it.
- A gate is labelled with its source (`judge` unless the owner scored it), so a cross-check
  number is never mistaken for a verdict of record.
- A memorization verdict only counts as current when its recorded rule contains `autojunk=False`.
  Probes from before that fix under-measured overlap (see `llm-lab.md` §1) and render as `void`.
- Every collector returns its own `error` instead of raising, so one broken source blanks one
  panel and never the page.

## What it never shows

No API key, `disk_token`, SSH credential or raw provider JSON. The GPU panel keeps an allowlist
(`name`, `status`, `gpu_model_label`, `price_per_hour_brl`, `daily_stopped_brl`, `deleting`,
`error_message`) and drops connection details; the key stays in the owner's `fish` environment
and `curl` reads the header from stdin. The instance host, port and user are validated against
strict patterns before they reach `ssh`, which is invoked as an argument list. The page has no
remote assets, so nothing leaves the machine except those two read-only provider requests.
