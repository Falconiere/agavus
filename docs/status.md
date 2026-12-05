# Status dashboard

A local, read-only page for one question: **how is the GPU training session going right now?** It
shows the current session of [gpu-session.md](gpu-session.md) as a calm live view that a
non-expert can read. It uses the Python standard library only and binds `127.0.0.1`. Its one
write is archiving a finished job on request (below); it never deletes a file. The only subprocess is `fish` (with `curl`), which lists the rented machines.

## Run it

```sh
uv run python -m agavus.status              # http://127.0.0.1:7863
uv run python -m agavus.status --port 8000
```

`AGAVUS_DATA_DIR` locates the data folder (see `.env.example`); a relative value resolves from the
repository root (`agavus.status.api.sources_from`). Nothing else is configured.

### Over HTTPS with Kiri

`ops/router` runs one Caddy container on Kiri. Its `dev.kiri.domain` label publishes the
dashboard at `https://status.agathe.kiri.localhost` and the chat (`python -m agavus.server`,
port 7861) at `https://chat.agathe.kiri.localhost`. Both processes keep running on the Mac,
because they need the private data folder, the models and the tunnel to the rented GPU. Caddy forwards
each name to `host.kiri.internal`. Kiri ends TLS with its local CA.

```sh
docker --context kiri compose -f ops/router/compose.yaml up -d
uv run --extra lab python -m agavus.server --run data/lab/runs/q-dialogue-sft-v2-100m \
  --bundle data/lab/export/bundles/texts-planalto-djen.json --gemma http://127.0.0.1:18864
```

With `--gemma`, Agathe (Gemma 4 with the adapter served as `agathe`, `--gemma-model`) writes
each answer on the GPU from the excerpts the chat retrieves (`agavus.server.gemma`). She takes
the asker's side with a firm opinion and practical ideas, cites only the excerpts shown, never
presumes the other party lies and never helps anyone get around a court order. Without the
flag the chat quotes the best passage, as before. The GPU server must be running
(`data/lab/gpu-session/teacher.py`), serving Agathe v2.3 (`agathe-sft-348527f7-e2`, shipped
2026-12-03). Every conversation goes to Agathe. `--gemma-base gemma-4-12b-it` would send a
conversation the area router rejects (the three-way rule's `reject`) to Gemma 4 alone; it is off
because v2.3 answers general civil law (OAB) better than the base model, 3.89 against 3.61,
where v2.1 and v2.2 answered it worse (docs/evals.md).

`--gemma-thinking` turns on Gemma 4's thinking mode: she reasons before answering, the chat shows
the thought folded above the answer ("Raciocínio"), and the reply budget grows from 900 to 2,000
tokens. v2.3 was trained without thinking, so its thought is untrained (2026-12-04). The excerpts
come from the named search (`agavus.model.named_search`, 2-5 s a question on the MacBook); since
2026-12-04 the chat runs on the MacBook, and Agathe can be served there with `mlx_lm.server`
(`data/lab/chat/serve_agathe.sh`) as well as on a rented GPU.

`--gemma-research URL` adds a research step (`agavus.server.research`): Gemma 4 alone, served
beside Agathe (`--gemma-research-model`), reads the question and calls tools for up to three
rounds: the law store by meaning, one article by law and number, STF/STJ precedents, and Exa's
web search limited to official sites (Planalto, `jus.br`, `def.br`, `leg.br`, `gov.br`;
`EXA_API_KEY`, US$ 0.007 a search). What it finds goes first among Agathe's excerpts, web pages
labeled "Pesquisa em <site>" so they are never cited as law, and each call shows in the folded
thought. A query with personal data (CPF, e-mail, phone) is never searched. The split exists
because Agathe's adapter lost Gemma 4's tool calling: 1 of 16 calls against 15 of 16 for Gemma
alone on eight chat questions (2026-12-04, `data/lab/chat/tool_probe.py`).

A name answers 502 while its process is stopped.

## What the page shows

In this order, all in the viewer's own time zone:

1. **Header**: "Agathe training", a state pill (Training, Finished, Failed, Waiting or No
   training running), the run name and "updated 3 s ago", which ticks every second.
   With no session file the hero card below is hidden unless a GPU is billing; to retire a
   finished run, move its `session.json` to `lab/gpu-session/archive/<run>.json`.
2. **Hero card**: the session's one-sentence message in large text, a progress ring ("Step 120 of
   965 (12%)"), the time left in plain words ("about 58 min left", "finishes around 16:42"), the
   training time so far, the money spent and the GPU price per hour, and the rented machine
   ("RTX 5090 · América do Norte, running for 1 h 12 min"). When the run is finished or failed
   and a machine is still running, an amber note says it is still billing and should be deleted.
3. **Stages**: the nine stages as numbered cards with an icon per status (done ✓, already done ↷,
   running spinner, failed ✕, not started ○), a plain explanation of what each does and why, its
   detail line and how long it took.
4. **Is the model learning?**: an inline SVG chart of the training loss (smooth line over a
   soft area) and the validation loss (ringed points), with gridlines, axis labels, the latest
   values and a tooltip on hover or touch. Under it, the beginner caption that explains what the
   two lines mean.
5. **Live log**: a terminal-style box, newest line at the bottom, each line stamped with its local
   time and a `MAC` or `GPU` badge. A filter switches between All, Mac and GPU. It follows the
   newest line only while you are at the bottom; scroll up and a "Jump to latest" button appears.
6. **Footer**: the path of the file it reads and "refreshes every second".

Times are shown as `15:27:03`, dates as `Tue 1 Dec, 15:27` (no date when it is today), ages as
"just now / 42 s ago / 3 min ago / 2 h ago" and durations as "45 s / 3 min / 1 h 12 min". The data
holds ISO UTC timestamps; no raw one reaches the screen. Numbers are rounded for people: loss to
three decimals, money to two, percentages to whole numbers.

If the session is `running` but its file has not been rewritten for 2 minutes, an amber banner
says so ("No update for 4 min — the session may have stopped. Run the same command again to resume
it."), the spinner pauses and the time left becomes "last estimate". A missing or invalid file
shows "No training session yet" (the invalid case adds why, naming the field and never its value).

The page has light and dark themes (`prefers-color-scheme`), works down to about 380 px wide,
respects `prefers-reduced-motion`, and loads nothing from the network: no fonts, scripts, images
or CDN. A `Content-Security-Policy` meta tag enforces that, so the page can only fetch its own two
JSON endpoints.

## How it stays live

| Poll | Endpoint | Reads | Period |
| --- | --- | --- | --- |
| Session | `/api/live` | only `session.json` (an atomic file read) | 1 s |
| Machines | `/api/status` | `GET /api/instances` through the owner's `fish` key wrapper | 30 s |

The two never wait for each other, and neither overlaps itself: a poll that is still running is
not started again. If `/api/live` fails, the page keeps the last data and shows a banner. Any other
path returns a JSON 404 and a failed request a JSON 500. Relative times are recomputed every
second from the data already on the page, without refetching.

The machine list needs the owner's GPU Brasil setup from [gpu-brasil.md](gpu-brasil.md):
`GPUBRASIL_API_KEY` in the interactive `fish` shell. Without it the page says it could not check
the machines; the rest keeps working.

## Training session file

`<data_dir>/lab/gpu-session/session.json` is written atomically by the GPU run orchestrator; the
dashboard only reads it (`agavus.status.session`). Fields: `run`, `updated_at` (ISO timestamp),
`state` (`running`/`waiting`/`complete`/`failed`), `stage`, `message` (one plain sentence),
`stages`, and optional `gpu`, `cost`, `training` and `log` (absent or `null` while unknown).

- `stages` lists any of the nine keys, unique and in this order: `preflight`, `gpu`, `connect`,
  `upload`, `setup`, `weights`, `train`, `fetch`, `finish`. Each has `status`
  (`pending`/`running`/`done`/`skipped`/`failed`) and optional `title`, `detail`, `started_at`,
  `finished_at`. The page always shows all nine; one the file omits is "not started yet", with
  the dashboard's own plain-language explanation of what it does and why.
- `gpu`: `label`, `price_per_hour_brl`, `instance_status`. Anything else (host, port, keys,
  `disk_token`) is dropped, and `gpu_key` is not shown.
- `cost`: `charged_brl`, `hours`. `training`: `step`, `total_steps`, `epoch`, `loss`,
  `validation_loss`, `learning_rate`, `seconds_per_step`, `eta_seconds`, and `history` (points of
  `step`, `loss`, `validation_loss`; the newest 1,000 are kept, ascending).
- `log`: a list of lines, oldest first, at most 300 (the newest 300 are kept):

  ```json
  "log": [{"at": "2026-12-01T18:23:31Z", "source": "mac", "text": "Training: step 12 of 12"},
          {"at": "2026-12-01T18:23:35Z", "source": "gpu", "text": "step 12/12 · loss 2.238"}]
  ```

  `at` is an ISO timestamp, `source` is `mac` (the orchestrator on this Mac) or `gpu` (the
  rented machine), and `text` is cut to 400 characters. A missing or `null` `log` is an empty
  list. A bad line (wrong type, unknown `source`, bad timestamp) invalidates the file like any
  other field.
- Every field is untrusted: wrong types, unknown stage keys or statuses, duplicate or
  out-of-order stages, bools, NaN/infinite, negative or oversized numbers and `step > total_steps`
  make the whole file invalid. The page writes every piece of this text with `textContent`, so
  markup in a message or a log line is shown as text, never run.

## Background jobs

Long jobs that are not a training run (re-embedding the research index, GPU batches) each
publish `<data_dir>/lab/jobs/<key>.json` through `agavus.status.jobs.Meter`, written
atomically. The page shows one card per job above the training session: a progress bar,
items done of total, speed over the last five minutes, time left with its clock time, where
it runs, GPU cost when known, and a plain-language note on what the job does. A job on a
rented GPU is mirrored by a watcher on this Mac
(`python -m agavus.retrieve.reindex watch-box --instance <id> --folder <box folder> --total N`).
Running jobs come first. A record that fails validation is left out; a running job with no
update for `stale_after` seconds (three minutes unless the job sets more) is marked as
possibly stopped, and a slow rate is shown per hour. The lab dialogue collection
(`data/lab/dialogue-collection/collect.py`) publishes one job per legal area against its
accepted-dialogue target.

A finished job (complete or failed) has an **Archive** button, and the card header has
**Archive finished** for all of them. Archiving moves the record to
`<data_dir>/lab/jobs/archive/<key>-<UTC time>.json`; nothing is deleted, and a running job is
never archived. The page sends `POST /api/jobs/<key>/archive` or `POST /api/jobs/archive` with
the header `X-Agathe-Action: archive`; a request without it gets 403, so another site cannot
archive through the browser.

## What the machine tile shows

The tile comes from the live machine list, not from the session file, so it shows what is billing
right now: the GPU label and how long the machine has been running (only when this session rented
it), "None rented" when nothing runs, or "Unknown" with the reason when the provider could not be
reached. When the session is finished or failed and a machine is still `running`, the amber note
names the hourly price and says to delete it. The dashboard never deletes anything itself.

## What it never shows

No API key, `disk_token`, SSH credential, host, IP address or port, and no raw provider JSON.
The machine list keeps an allowlist (`name`, `status`, `gpu_model_label`, `price_per_hour_brl`,
`daily_stopped_brl`, `deleting`, `error_message`) and drops connection details; the key stays in
the owner's `fish` environment and `curl` reads the header from stdin. The only provider call is
the read-only `GET /api/instances` that [gpu-brasil.md](gpu-brasil.md) lists as needing no
approval. The page has no remote assets, so nothing leaves the machine except that one request.
