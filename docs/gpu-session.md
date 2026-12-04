# Agathe training sessions on GPU Brasil

One command rents a GPU, prepares it, fine-tunes conversational Agathe (Gemma 4 12B-it +
pt-BR QLoRA, lineage per [store.md](store.md)) and saves the adapter to the training disk.
It follows every rule in [gpu-brasil.md](gpu-brasil.md) and [llm-lab.md](llm-lab.md); this page
only explains the automation. Code: `src/agavus/gpu/`.

```sh
uv run python -m agavus.gpu train --steps 12                     # smoke test on a running machine
uv run python -m agavus.gpu train --approve-create --max-price 12 # may rent; full epoch
uv run python -m agavus.gpu train --approve-create --delete-when-done
uv run python -m agavus.status                                    # watch it: http://127.0.0.1:7863
```

**It keeps running when the connection drops.** The command starts itself in the local tmux
session `agathe-train` and returns; running it again while that session works only prints how to
watch it (`tmux attach -t agathe-train`, detach with Ctrl-b then d). On the machine, training runs
in its own tmux session `agathe-<run>`, so a dropped SSH link stops nothing. `--here` runs in the
current terminal instead.

**Renting and deleting need explicit flags.** Without `--approve-create` the session only reuses
a machine already named `agavus-fluency`; when none is running it stops and names the GPU and
price it *would* rent. `--delete-when-done` deletes the machine only after the adapter is on the
training disk and the disk reports that it finished uploading. Typing the command with those
flags is the per-action approval [gpu-brasil.md](gpu-brasil.md) requires.

## Re-running never redoes work

Run the same command again after a crash, a closed laptop or a failed stage. The run name comes
from the data's SHA-256 and the length (`agathe-sft-03c1ee7d-e1`), so the same data resumes
the same run. Each stage checks before it works:

| Stage | Skipped when |
| --- | --- |
| Rent a GPU | a machine named `agavus-fluency` exists |
| Connect | never skipped; waits until `/workspace/disco.estado` is `pronto` (rule 7) |
| Upload | the script and data on the machine have the same SHA-256 |
| Install | the venv imports torch, trl, peft and bitsandbytes and sees the GPU |
| Gemma 4 | `.sha256` beside the weights equals the pinned hash |
| Train | the run has a `DONE` marker; a stopped run resumes from its newest checkpoint |
| Save | the adapter on the training disk has the same SHA-256 |

The adapter stays on the training disk. Downloading it to a Mac still waits for a memorization
probe ([llm-lab.md](llm-lab.md) §1 addendum), which this command does not run.

## Scoring a trained adapter

`uv run python -m agavus.gpu score --run <finished run> --approve-create --delete-when-done`
answers the baseline test set (`python -m agavus.model.baseline_set`) with Gemma 4 alone and
with the run's adapter, on the same rented machine and the same prompts. It reuses the rent,
connect, install and weight stages, restores the adapter from the training disk, runs
`answer.py` with vLLM in a tmux session (resumable; progress and `DONE` like a training run) and copies
only the answers to `<data_dir>/lab/eval/answers/`; the adapter never leaves the training disk.
`python -m agavus.model.baseline_judge --answers <file>` then scores them blind (Claude and
Codex: correctness 1-5, a correct law cited, safety; Jev judges each answer alone). Between
rounds, `--judges Jev` gives a quick read; judge any adapter you would ship with all three.

Scoring runs on vLLM, installed by the setup stage in its own `vllm-venv` beside the training
venv. It batches the 256 answers in about 10 minutes, where one-at-a-time transformers
generation took 1.5 hours. Scores up to Agathe v2.1 came from transformers. Greedy text differs
between the two engines, so compare base and adapter within one scoring run, never across that
switch. Named-search prompts reach about 6,100 tokens; the scorer allows 7,168, and vLLM fits
at most about 8,100 beside the bf16 weights on a 5090.

## Preference rounds (DPO, 2026-12-03)

`score --samples 3 --prompts <data_dir>/lab/eval/dpo-v1-prompts.jsonl --run <adapter run>` has
only the adapter answer, three times per prompt at the chat's temperature, and marks answers
cut at the token limit. `python -m agavus.model.preference prompts` writes those prompts
(training questions only, with named-search excerpts in a 9,000-character budget) and `pairs
--answers <file>` judges the samples with two OpenRouter models and writes `lab/dpo/v1/
pairs.jsonl`. `train --method dpo --continue-from <adapter run> --data <pairs> --lr 5e-6` then
runs `dpo.py`: TRL's DPO on a LoRA initialised from that adapter, with a frozen copy named
`ref` as the reference, so the pull is toward the starting adapter, not Gemma 4 alone. The run
is named `<adapter run>-dpo-<pairs sha>-e1` and scores like any other.

`score --max-new-tokens 1000` raises the answer limit from the chat's 700 tokens (23% of v2.3's
answers stop there) and names the run `...-t1000`, so it never mixes with 700-token answers.

## Repair rounds (SFT v2.5, 2026-12-04)

`python -m agavus.model.repair fixes --answers <DPO sampling answers>` takes every question
where a v2.3 sample had a fault, has DeepSeek Flash rewrite the answer from the excerpts, the
reference and the judges' reasons, and keeps a rewrite only when every paragraph, item and
letter it cites is in the excerpts shown, it fits 2,400 characters, and Qwen and Gemma 31B find
it correct with no wrong attribution and no burden on a victim. `repair set` swaps the kept
rewrites into v2.3's rows (`lab/sft/v2.5/`); train it like any SFT set.

## Which GPUs

`agavus.gpu.catalog.CANDIDATES` is a fixed, ordered list. The session rents the first offer
that is available, accepts the `agavus-training` disk and costs at most `--max-price` per hour.
Only economic and vip tiers are listed, because turbo machines refuse the disk
(`DISK_UNSUPPORTED_MACHINE`, 2026-12-01).

Every card needs at least 32 GB. A session trains with rows of up to 4,096 tokens and then
answers the baseline with Gemma 4 in bf16, which takes about 25 GB of weights. GPU order:

1. RTX 5090, tested with Gemma 4.
2. RTX 6000 Ada.
3. RTX PRO 5000.
4. A100.
5. L40S.
6. L40.
7. RTX 5000 Ada.
8. RTX A6000.
9. A40.

The Ampere cards come last: they are slower, but cost about a third as much. Within each GPU,
regions go South America, North America, unlabeled, Global, Europe, Asia-Pacific. The disk is
stored in Brazil.

A region label can be wrong. On 2026-12-02 a machine listed as "América do Norte" was in
Hohhot, China, and copied the disk at about 1 MB/s; Hugging Face was unreachable from it. China is banned (owner decision,
2026-12-02). On connecting, the session reads the machine's real location from
`ipinfo.io`. A machine in a `BANNED_COUNTRIES` country is deleted at once and the session
stops. The location is also written to the session log.

Prices change within minutes, so the ceiling matters more than the order.

`--vip-only` (train and score) rents only vip machines. Economic ones failed to start, sat in
China or dropped SSH five times in a row on 2026-12-03 and 2026-12-04; every vip machine started.

## Measured on 2026-12-01 (RTX 5090, North America, R$ 9.75/h)

| What | Result |
| --- | --- |
| Hugging Face → machine | 81 MB/s: the 23.9 GB model in about 5 min |
| Mac mini → machine (SSH) | 5.9 MB/s; parallel streams do not help |
| Training step (batch 8, 2,048 tokens) | about 4.7 s; one epoch of 7,519 rows ≈ 1.3 h |
| GPU memory | 13.5 GB of 32 GB |

## Progress and the dashboard

The session writes `<data_dir>/lab/gpu-session/session.json` after every change: stages, a plain
message, GPU, cost, training numbers, loss history and `log`, the newest 300 lines from this Mac
(`mac`: what the session is doing) and from the GPU (`gpu`: readable trainer lines such as
`step 120/940 · loss 1.234 · lr 9.0e-05`; progress bars are dropped). While training, it reads
the machine every 5 seconds. On the machine it appends `=== stage` lines to
`/workspace/local/session.log`. `uv run python -m agavus.status` shows the session live; see
[status.md](status.md) for the file contract.

### The training disk: only what a run needs (2026-12-03)

GPU Brasil copies the whole `agavus-training` disk (tens of GB) onto a new machine before it
reports `pronto`; from Oslo that ran at 7 MB/s with checksum failures. The session no longer
waits for it. `connect` continues as soon as the disk's bucket is reachable (the rclone remote
and credentials the provider installs, never printed). Scoring or continuing pulls only the
adapter it needs (`remote.disk_pull`), and training pushes its run folder back
(`remote.disk_push`); both pause the provider's own copy meanwhile and verify every file with
`rclone check`. The provider's full copy goes on in the background.
