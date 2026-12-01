# Agathe local training measurements

Measured on 1 December 2026 on an M2 Max MacBook with 96 GiB of unified memory.
All run directories, prompts and model artifacts stay in the private lab workspace.

## The two billion-parameter-scale candidates

Both runs used the same 32,768-token tokenizer, public statutory token windows, held-out
window, seed, AdamW settings and FP32 precision on MPS. Five batch-one warm-up updates
preceded twenty measured updates of 1,024 targets each. Diagnostics and reload checks ran
outside the timing interval.

| Blocks | Width | SwiGLU | Heads Q/KV | Parameters | Train tokens/s | Training peak GiB | Prompt ms | Cached tokens/s | Held-out loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 22 | 2,048 | 5,440 | 32/8 | 1,033,201,664 | 856.14 | 24.10 | 40.25 | 52.75 | 7.573 |
| 40 | 1,536 | 4,096 | 24/6 | 1,041,360,384 | 791.60 | 27.13 | 132.53 | 42.24 | 7.431 |

The 22-block pilot trained 8.2% faster. Every block in both candidates received a finite,
nonzero gradient. Both passed causal masking, cached-score tolerance and optimizer replay.
The per-block diagnostics and the exact file hashes are in each run's `profile.json`.
The selection measures training speed. Twenty timed updates cannot establish Portuguese fluency.

The admitted, deduplicated training split contained 79,195,748 DJEN tokens,
436,098 federal tokens, 3,324,322 Planalto tokens and 91,385 attributed Wikipedia tokens.
The count reserves whole cases and statute families and excludes the exam statutes.
The large raw FineWeb and Wikipedia Parquet downloads are outside this inventory.
At 856.14 tokens/s, 83,047,553 targets take approximately 26.9 hours. Two billion
and five billion training targets take approximately 27 and 68 days of uninterrupted
training respectively, before evaluation and checkpoint overhead.

A separate 22-block batch-two trial reached 979.55 tokens/s. BF16 on this Mac reached
605.04 tokens/s. Neither changed the batch-one selection protocol.

## Smaller growing checkpoints

A parameter is an adjustable model weight. A cumulative training token is a next-token
target processed over all stages, including later passes through the training corpus.
A context window is the number of tokens the model can read together in one example.
The standard checkpoints use a 1,024-token context.

Each small stage trains on one million additional targets. The initial stage uses batch one.
Later stages use batch four after a 65,536-target pilot measured 41.0k, 51.1k, 50.5k
and 50.5k tokens/s at batches 1, 4, 8 and 16 respectively. The corresponding peak
footprints were 1.51, 2.96, 4.46 and 9.42 GiB. Training speed and optimizer update counts
depend on batch size.

The growth command verifies the tokenizer, parent weights, original token prefix and fixed
validation window. It copies existing weights and Adam moments, adds two residual blocks
with zero output, and can widen the feed-forward network with initially zero output
from new channels. It checks the starting scores against the parent. Each stage saves
its own weights and optimizer and checks that reloading reproduces the next update.

To reproduce, set `TOKENIZER` to the installed Agathe tokenizer and use new output
directories under the private lab workspace. The default device is CPU.

```sh
uv run --extra lab python -m agavus.model.pilot_data
uv run --extra lab python -m agavus.model.depth_pilot wide --device mps \
  --tokenizer "$TOKENIZER" --batches data/lab/depth-inputs/batches.pt --out "$RUNS/wide"
uv run --extra lab python -m agavus.model.depth_pilot deep --device mps \
  --tokenizer "$TOKENIZER" --batches data/lab/depth-inputs/batches.pt --out "$RUNS/deep"
uv run --extra lab python -m agavus.model.depth_pilot compare "$RUNS" 83047553
uv run --extra lab python -m agavus.model.small_run prepare --tokens 1000000 --corpus "$RUNS/a.pt"
uv run --extra lab python -m agavus.model.small_run train --tokenizer "$TOKENIZER" \
  --corpus "$RUNS/a.pt" --device mps --out "$RUNS/one-million"
uv run --extra lab python -m agavus.model.small_run prepare --tokens 2000000 --corpus "$RUNS/b.pt"
uv run --extra lab python -m agavus.model.small_run train --tokenizer "$TOKENIZER" \
  --tokens 2000000 --corpus "$RUNS/b.pt" --parent "$RUNS/one-million" --prior-corpus "$RUNS/a.pt" \
  --layers 13 --batch 4 --device mps --out "$RUNS/two-million"
```

For subsequent stages, prepare the next cumulative budget and pass the previous checkpoint
and token file. Once the training split is exhausted, `prepare --repeat` explicitly starts
a second pass. Set `--layers` and `--inner-width` to the measured sizes below.

| Stage | Parameters | Layers | FFN width | Cumulative targets | Seconds | Tokens/s | Validation loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| one-million | 1,003,156 | 11 | 64 | 1,000,000 | 29.3 | 34,086 | 6.482 |
| two-million | 1,018,724 | 13 | 64 | 2,000,000 | 31.6 | 31,608 | 6.340 |
| params-2m | 2,001,972 | 15 | 832 | 3,000,000 | 39.1 | 25,588 | 6.146 |
| params-3m | 3,003,364 | 17 | 1,432 | 4,000,000 | 44.0 | 22,753 | 5.908 |
| params-4m | 4,002,068 | 19 | 1,904 | 5,000,000 | 46.9 | 21,311 | 5.746 |
| params-5m | 4,990,020 | 21 | 2,280 | 6,000,000 | 51.6 | 19,397 | 5.425 |
| params-6m | 5,996,116 | 23 | 2,600 | 7,000,000 | 53.8 | 18,575 | 5.298 |
| params-7m | 6,992,132 | 25 | 2,864 | 8,000,000 | 60.3 | 16,575 | 5.187 |
| params-8m | 8,004,276 | 27 | 3,096 | 9,000,000 | 65.9 | 15,183 | 5.142 |
| params-9m | 8,996,932 | 29 | 3,288 | 10,000,000 | 71.7 | 13,946 | 4.981 |
| params-10m | 10,012,436 | 31 | 3,464 | 11,000,000 | 81.3 | 12,304 | 5.049 |

Every row uses residual width 28. The screened public statutory training stream contains
3,760,427 first-pass target positions. The later rows include repeat exposures.
The original 5M and 10M checkpoints and their optimizers remain individually reloadable.
The 10M checkpoint hash is `6b8b7e3b1a9263f660562f294befeccc8f1ccf95e6fd722aa63024e4e59896ad`.

## Portuguese conversation fine-tuning

One seeded supervised pass used 5,446 distinct, residual-scan-filtered
everyday training dialogues from the lab's existing Maritaca S5 collection. The 288
development dialogues were held out. The assistant-token objective masked user turns.
The final validation loss moved from 8.038 to 6.497.
Both models generated responses to the same 12 development prompts. The evaluator
received anonymized response labels in shuffled order, balanced within pairs.
Claude Opus 5.5 at high effort rated both models 1/5 for fluency and adequacy.
This is a development-set judge assessment. Human evaluation and release gates remain open.

### Next model target

The owner selected **Agathe 100M parameters after Portuguese fluency training**.
The current 10M experiments measure conversational continuity and source-grounded legal
responses on held-out prompts. The 100M target is a future training milestone.
Earlier 100M checkpoints remain available as comparison baselines.

The dialogue collection prioritizes fictional Brazilian family-law and Maria da Penha
cases. The teacher sees public statute passages. Multi-turn examples cover requests for
clarification, follow-up source requests and questions about facts missing from a file.
The collector checks each cited passage against the local official snapshot. External
reviewers see the synthetic turns and the public evidence. The byte target counts
accepted dialogue text in the unified store. Model evaluation uses separate conversations.

### Measuring the 10M model after fluency training

The wider 10,036,032-parameter checkpoint (width 192, seven layers) completed 16M
Portuguese pretraining targets. Its next pass used 96 screened passages from two
licensed Brazilian publications, with 11 passages from a third publication held out.
A supervised pass used 5,446 everyday conversations and five independently accepted
fictional legal cases. Loss on the 288 everyday development dialogues fell from 5.46
to 3.90. Each stage has its own checkpoint and source fingerprint.

On eight two-turn Portuguese development conversations, each model saw its own first
answer before the follow-up. Each reviewer scored the shuffled, anonymous conversations
and had to rank two known-good responses above their faulty counterparts. The wider
checkpoint missed all three exact-format instructions. For example, it remembered
Saturday but appended an invented time. The dashboard shows the per-checkpoint scores.

A separate legal reading probe presents two verified passages, asks which supports the
question and permits an insufficient-evidence answer. It reverses the passage order
for each of four answerable and two unanswerable questions. Both the earlier wider
checkpoint and the final one scored 0/12 for free generation and 4/12 when restricted
to three labels. A constant choice also scores 4/12. Neither selected the correct
source in both orders on any of the four questions. The separate official extractor
passed eight paraphrases covering two definitions. The reserved dialogue exam and
native-speaker assessment are needed for broader claims.

## KV caching and experimental long input

Standard model generation reuses the rotated keys and values in each layer across decode
steps. Multi-token prefill after a cached prefix applies causal and sliding-window masks.
On a 16-position MPS probe, the 5M model retained every argmax, with maximum absolute
score difference 2.4e-6. Cached versus full-prefix evaluation reached 128.7 versus 93.0
tokens/s. The 1B adapter retained every argmax, with maximum difference 2.1e-5 and
52.6 versus 38.8 tokens/s. These timings cover this short probe only.

The experimental sparse-attention runner processed 1,000,000 native tokens on the
11-layer checkpoint with a bounded K/V cache. It recalled 0/3 markers at the end of the
input. The production neural window is still 1,024 tokens. The document chat supports
large texts through local excerpt retrieval, with paragraph references.

## Retrieval and adapters

The 22-block weights were frozen before fitting rank-8 query/value adapters on three
Gemma 4 examples that passed Claude review. A matched development comparison used the
existing 100M checkpoint, the 22-block base and the adapted model on the same four everyday
and eight legal questions. All three deferred on the six answerable legal items and both
negative items. Each had zero correct citations and zero unsupported legal answers shown.
This comparison did not establish a fluency or task improvement. Promotion is held.

The independent retrieval-window audit and the adapter evaluation measure different things.
The audit records which official passage and citation survive each actual prompt window.
The evaluator requires a verbatim excerpt under its own visible source heading before
displaying a legal answer. Its frozen inputs, results and gate failures remain under
`data/lab/depth-inputs/` and `data/lab/depth-pilot/`.

Across 40 retrieval inputs, 33 prompts exceeded 1,024 tokens. Eight lacked the gold article
among the retrieved hits. Clipping removed gold support in 22 inputs and removed the
selected quote or citation in 24. The audit required deferral on 19 initially quoted answers.

## Family law and domestic violence media

The local media pilot covers direito de família and Maria da Penha / violência doméstica.
FFmpeg extracts the audio track, filters low-frequency noise and normalizes loudness
before writing 16 kHz mono PCM. Whisper small transcribes in Portuguese on the local
machine. The collection keeps the source URL, credit, date, license, media hash,
timestamped transcript and a separate evaluation decision in the private research workspace.
The unified store indexes each recording's review and artifact fingerprint.

The first two recordings total 14 minutes 33 seconds. On the first 45 seconds of each,
Whisper base differed from small by 3 word edits for shared custody and 9 for domestic
violence. Both models counted the same number of negations, yet the smaller reference
run identified Limeira where Whisper small had transcribed Lima. A separate synthetic
86-word control had one insertion and preserved all five negations. Real-media word error
rates require a verified transcript. Both complete recordings are held for review before
training. The source media are [TV BrasilGov on shared custody](https://commons.wikimedia.org/wiki/File:Guarda_compartilhada-_entenda_como_funciona.webm)
and [TV Cidade Limeira on domestic violence](https://commons.wikimedia.org/wiki/File:V%C3%ADdeo_GCM,_apoio_da_TV_Cidade_Pra%C3%A7a_Toledo_Barros_recebeu_mobiliza%C3%A7%C3%A3o_em_defesa_da_vida_das_mulheres.webm).
