# Training efficiency and scaling evidence for small LMs (100M–1B) pretrained from scratch on one RTX 4090

Context: "Agathe" is a 100.7M Qwen-style decoder (RoPE, RMSNorm, SwiGLU, GQA, tied embeddings, own 32k BPE,
bf16, fused attention) in custom PyTorch, trained from scratch. Its 60k-step pretraining took ~2.9 h on a
4090. Budget: rented 4090 at ~R$6/h, tens to low thousands of R$. Research date: 2026-11-28.

## 1. modded-nanogpt speedrun: which techniques mattered, and what transfers to one 4090

### Takeaway
The largest algorithmic wins for GPT-2 124M were Muon (about 1.35–1.66x), the early architecture bundle
(ReLU², QK-norm, zero-init projections, about 1.47x on the record), value/embedding skips with logit softcap,
and long-context document-masked FlexAttention with sliding windows (about 1.5x). All of these run on one
4090. Later records (2025–26) rely mostly on 8xH100 systems work (comms, FP8 kernels, FA3, CUDA graphs) that
doesn't carry over, or that changes the model class (huge hashed n-gram tables). An independent 2x4090
replication saw a 3.2x total speedup from roughly six changes, and a single-4090 port reached the 3.28 target
in about 90–115 min on about 0.92B tokens.

### Cited Findings
**Benchmark definition**
- Target: 3.28 val cross-entropy on FineWeb. The current code reaches it in "under 330M tokens", against 10B tokens for the llm.c GPT-2 replication — [modded-nanogpt README](https://github.com/KellerJordan/modded-nanogpt)

**Record progression, 124M track, 8xH100** — all from [modded-nanogpt README](https://github.com/KellerJordan/modded-nanogpt)

| # | Time | Change | Date |
|---|---|---|---|
| 1 | 45 min | llm.c baseline | 05/28/24 |
| 2 | 31.4 min | tuned LR + rotary embeddings | 06/06/24 |
| 3 | 24.9 min | Muon introduced | 10/04/24 |
| 4 | 22.3 min | Muon improvements | 10/11/24 |
| 5 | 15.2 min | padded embeddings, ReLU², zero-init projections, QK-norm (largest single jump: 22.3→15.2) | 10/14/24 |
| 7 | 12.0 min | PyTorch 2.5 upgrade | 10/18/24 |
| 8 | 10.8 min | untied embedding and head | 11/03/24 |
| 9 | 8.2 min | value and embedding skip connections, momentum warmup, logit softcap | 11/06/24 |
| 10 | 7.8 min | bf16 activations | 11/08/24 |
| 11 | 7.2 min | U-net skip pattern, doubled LR | 11/10/24 |
| 12 | 5.03 min | 1024-ctx dense causal attention → 64K-ctx FlexAttention | 11/19/24 |
| 13 | 4.66 min | attention window warmup | 11/24/24 |
| 14 | 4.41 min | value embeddings | 12/04/24 |
| 15 | 3.95 min | U-net value embeddings | 12/08/24 |
| 18 | 3.4 min | logit softcap lowered from 30 to 15 | 01/04/25 |
| 19 | 3.142 min | FP8 head, offset logits, LR decay to 0.1 instead of 0 | 01/13/25 |
| 26 | 2.863 min | batch starts aligned with EoS, cooldown fraction 0.45 | 07/13/25 |
| 29 | 2.731 min | Flash Attention 3, max_doc_len 2048 | 09/03/25 |
| 41 | 2.345 min | NorMuon | 10/24/25 |
| 43 | 2.284 min | cautious weight decay with schedule | 11/10/25 |
| 46 | 2.203 min | batch size schedule | 11/29/25 |
| 51 | 2.075 min | embed retied to lm_head | 12/19/25 |
| 53 | 1.988 min | multi-token prediction; embed/lm_head untied at 2/3 of training | 12/22/25 |
| 62 | 1.655 min | bigram hash embedding | 01/19/26 |
| 72 | 1.496 min | higher minimum LR, max_seq_len schedule | 02/10/26 |
| 88 | 1.243 min | prefix-token-prediction auxiliary loss | 07/13/26 |
| 92 | 0.665 min | sampled softmax, full FP8 MLP, 84.6M-row hashed n-gram table, ANVIL optimizer, depth reduction, full CUDA-graph capture | 08/30/26 |

**Other tracks and running notes**
- GPT-2 Medium (350M) track, target 2.92 loss: llm.c baseline 5.8 h, then 29.3 min when scaled up from the small track (01/18/25), then 17.35 min (12/31/25) — [modded-nanogpt README](https://github.com/KellerJordan/modded-nanogpt)
- On fewer GPUs, change `--nproc_per_node`, which "should not change the behavior of the training". If memory runs out, reduce the FlexAttention sequence length, which does change training. torch.compile adds about 7 min the first time — [modded-nanogpt README](https://github.com/KellerJordan/modded-nanogpt)

**2x RTX 4090 replication (Tyler Romero; speedup columns computed from his times)** — [Tyler Romero worklog](https://www.tylerromero.com/posts/nanogpt-speedrun-worklog/)

| Step | Change | Time | Tokens | Throughput | Speedup |
|---|---|---|---|---|---|
| 0 | baseline | 8.13 h | 6.44B | 221k tok/s | — |
| 1 | RoPE, ReLU², no grad clip, trapezoidal LR | 7.51 h | 5.07B | 188k tok/s | 1.08x |
| 2 | Muon | 4.53 h | 3.04B | 187k tok/s | 1.66x, the largest single gain |
| 3 | dataloading tweaks, PyTorch 2.6 | 4.26 h | — | 216k tok/s | — |
| 4 | logit softcap 30 | 4.01 h | — | — | 1.06x |
| 5 | packed docs, FlexAttention, 32k seq length | 2.55 h | 1.88B | 205k tok/s | 1.57x |

- Total speedup 3.2x. The author calls the FlexAttention gain partly a "hack against the target metric" because of longer sequences. Batch was 262,144 tokens/step — [Tyler Romero worklog](https://www.tylerromero.com/posts/nanogpt-speedrun-worklog/)

**Single RTX 4090 port**
- Reached 3.25 val loss in ~90 min with ~0.92B tokens at ~160k tok/s peak ("up to ~163,000 tokens/sec") — [nanoGPT_1GPU_SPEEDRUN](https://github.com/Deveraux-Parker/nanoGPT_1GPU_SPEEDRUN)
- A second script reached 3.286 in ~115 min at ~130–140k tok/s — [nanoGPT_1GPU_SPEEDRUN](https://github.com/Deveraux-Parker/nanoGPT_1GPU_SPEEDRUN)
- Techniques: Muon, FlexAttention with document-causal masks, 3 value-embedding tables, U-net skips, RoPE, tanh softcap 30, async pinned loader, progressive context 256→1792, FP8 linears via torchao. It needs PyTorch nightly, and recompiles cause "lag spikes" at window doublings — [nanoGPT_1GPU_SPEEDRUN](https://github.com/Deveraux-Parker/nanoGPT_1GPU_SPEEDRUN)
- This is a community project with no independent reproduction found.

### Inferences
- Throughput per 4090 for a 124M model at seq 1024 in bf16 is about 94–110k tok/s: the 2x4090 run gave 188–221k tok/s aggregate. With torchao FP8 linears it reaches about 130–160k tok/s.
  - Check with 6ND: 6 × 124M × 110k ≈ 82 TFLOP/s, about 50% of the 165 TFLOPS bf16 peak. Attention adds roughly 15% at 1024 ctx (≈12·L·T·d FLOPs per token), so true MFU is about 55–57%. That is plausible for a compiled small model.
- Ranked by expected gain per hour of engineering for Agathe, which already has RoPE, RMSNorm, GQA and fused attention:
  1. Muon for 2D hidden matrices, with AdamW for embeddings, head and gains.
  2. Document-masked attention on packed sequences. Agathe trains on many short legal documents, so masking also fixes cross-document contamination (see §8).
  3. QK-norm, plus zero-init of output projections.
  4. Logit softcap (~15–30).
  5. WSD or trapezoidal LR with a long cooldown. The record uses a cooldown fraction of 0.45 and decays the LR to 0.1x rather than 0.
  6. Value embeddings and U-net or embedding skips. These are cheap in compute but add parameters (each value embedding is a V×d table).
- ReLU² versus SwiGLU: the speedrun picked ReLU² at 124M, while MobileLLM found SwiGLU +1.3 points over ReLU (§5). There's no head-to-head result for Agathe's setup, so keep SwiGLU unless an A/B test says otherwise.
- Not transferable or low value on one 4090:
  - Comms optimizations (reduce_scatter, overlap).
  - FA3: the speedrun's record 29 uses FA3; that it targets Hopper is background knowledge, not verified this session (see Gaps).
  - The 84.6M-row hashed n-gram table in record 92 makes the model far bigger than 124M, so it is no longer comparable to Agathe's parameter budget.
- Speedrun results optimize "time to a fixed FineWeb loss at about 0.3–1B tokens". Gains from tricks tuned for short runs (high LR, aggressive window schedules) may shrink at 10–30B tokens. Wen et al. (§2) show optimizer gains shrinking with scale and token ratio.

### Gaps
- No primary-source per-technique ablations at matched tokens. The times above are cumulative record deltas, confounded by co-changes and PyTorch upgrades.
- FlashAttention-3 support on Ada (4090) wasn't verified this session. I believe FA3 is Hopper-focused, so a 4090 would use FA2, PyTorch SDPA or FlexAttention.
- The details of the MTP variant in record 53 (number of heads, weight schedule) weren't read.

## 2. Muon optimizer: evidence at scale, hyperparameters, pitfalls

### Takeaway
Muon is the best-evidenced optimizer swap. Moonshot reports about 2x compute efficiency versus AdamW, needing
~52% of AdamW FLOPs at compute-optimal scaling, once weight decay and RMS-matched update scaling are added.
An independent, carefully tuned benchmark finds a smaller gain that shrinks with size: ~1.4x at 0.1B and
~1.1x at 1.2B. At Agathe's 100M scale, expect about 1.3–1.6x fewer tokens to reach the same loss, with under
1% FLOP overhead.

### Cited Findings
**Algorithm and overhead (Keller Jordan)**
- Muon applies SGD-momentum (Nesterov by default), then approximately orthogonalizes the update with 5 Newton–Schulz steps, coefficients (3.4445, −4.7750, 2.0315) — [Keller Jordan, Muon blog](https://kellerjordan.github.io/posts/muon/)
- Use it only on 2D hidden weights. Use AdamW for scalars/vectors, input embedding and output head. Treating Q, K and V separately beats a fused QKV matrix — [Keller Jordan, Muon blog](https://kellerjordan.github.io/posts/muon/)
- FLOP overhead is at most about T·m/B (iterations × model dim ÷ batch tokens), estimated at ~0.7% for the speedrun — [Keller Jordan, Muon blog](https://kellerjordan.github.io/posts/muon/)

**Reported gains (author claims)**
- 1.35x on the speedrun — [Keller Jordan, Muon blog](https://kellerjordan.github.io/posts/muon/)
- A 1.5B model reached GPT-2 XL HellaSwag in 10 8xH100-hours, against 13.3 for AdamW — [Keller Jordan, Muon blog](https://kellerjordan.github.io/posts/muon/)
- Open caveats: slower per-step wallclock, and limited large-scale evidence (as of the blog's writing, an older 2024 source) — [Keller Jordan, Muon blog](https://kellerjordan.github.io/posts/muon/)

**Moonshot, "Muon is Scalable" (Feb 2025)**
- Raw Muon update RMS for an A×B matrix is 1/√max(A,B). They scale it by 0.2·√max(A,B) to match AdamW's typical RMS (0.2–0.4) and add decoupled weight decay: W ← W − η(0.2·O·√max(A,B) + λW) — [Muon is Scalable (HTML)](https://arxiv.org/html/2502.16982)
- This lets Muon reuse AdamW's LR and WD. RMS 0.2 and 0.4 performed similarly and better than 0.05, 0.1 or 0.8 — [Muon is Scalable (HTML)](https://arxiv.org/html/2502.16982)
- Settings: momentum 0.95 Nesterov, N=5 Newton–Schulz steps (N=10 was no better), WD 0.1 — [Muon is Scalable (HTML)](https://arxiv.org/html/2502.16982)
- AdamW-optimal LRs reused for Muon: 9.503e-4 at 399M down to 8.305e-4 at 1.5B — [Muon is Scalable (HTML)](https://arxiv.org/html/2502.16982)
- Scaling law fits: Muon needs ~52% of AdamW FLOPs. Loss fits at seq 8K: Muon 2.506·C^−0.052, AdamW 2.608·C^−0.054 — [Muon is Scalable (HTML)](https://arxiv.org/html/2502.16982)
- Moonlight is a 3B-active/16B-total MoE trained on 5.7T tokens with Muon — [Muon is Scalable (abs)](https://arxiv.org/abs/2502.16982)
- Pitfalls:
  - Without weight decay, weights and layer-output RMS keep growing beyond bf16's high-precision range.
  - Max attention logits exceeded 100 early in some layers.
  - Weight decay on RMSNorm gamma was "crucial" for stability.
  - Optimizer mismatch: AdamW-pretrained models fine-tune suboptimally with Muon and vice versa. Muon-pretrained models were best when SFT also used Muon.
  - Source: [Muon is Scalable (HTML)](https://arxiv.org/html/2502.16982)

**Independent benchmark (Wen et al., Sep 2025)**
- 10 optimizers at 0.1B–1.2B params and 1–8x Chinchilla data — [Fantastic Pretraining Optimizers (abs)](https://arxiv.org/abs/2509.02046)
- Matrix-based optimizers (Muon, SOAP) are fastest, but their speedup over well-tuned AdamW shrinks from ~1.4x at 0.1B to ~1.1x at 1.2B — [Fantastic Pretraining Optimizers (abs)](https://arxiv.org/abs/2509.02046)
- Claimed 1.4–2x speedups shrink against tuned baselines. Intermediate checkpoints can mislead because rankings flip during LR decay — [Fantastic Pretraining Optimizers (abs)](https://arxiv.org/abs/2509.02046)

**Speedrun Muon variants:** NorMuon, Polar Express (replacing Newton–Schulz) and cautious weight decay each took ~1–3% off record times in late 2025 — [modded-nanogpt README](https://github.com/KellerJordan/modded-nanogpt)

### Inferences
- For Agathe (~100M), Wen et al.'s ~1.4x at 0.1B is the most conservative well-controlled estimate. Moonshot's 2x figure comes from 399M–1.5B at seq 8K, under its own baselines.
- Muon keeps one momentum buffer instead of Adam's two, which saves about 4 bytes/param fp32 on matrix params. That matters for fitting 1B on 24 GB (§9).
- Moonshot's SFT-mismatch result implies that if Agathe pretrains with Muon, its SFT stage should also use Muon.
- Compare optimizers only at end-of-training (post-cooldown) checkpoints. Compare in small A/B runs (e.g., 100M on 1–2B tokens, about 3–5 GPU-h each) before committing a long run.

### Gaps
- No primary source on Muon behavior with very small batches (e.g., <64k tokens/step), which a 4090 may force at 1B.

## 3. WSD (warmup-stable-decay) schedule and MiniCPM's small-model findings (muP / "model wind tunnel")

### Takeaway
WSD (constant LR followed by a short decay) matches cosine. It lets you branch cooldowns from any stable
checkpoint, which enables continual training, cheap scaling-law studies, and mixing high-quality data in the
decay. A decay of about 10–20% of steps is enough. 1-sqrt decay beats linear, and dropping in high-quality
or SFT-like data during decay gives large benchmark jumps. MiniCPM's muP "wind tunnel" found LR≈0.01 stable
from 0.04B to 2.1B and a compute-optimal ratio of ~192 tokens/param.

### Cited Findings
**MiniCPM (2024): WSD**
- A decay of ~10% of tokens was sufficient, and 2.5% "falls short" — [MiniCPM (HTML)](https://arxiv.org/html/2404.06395v3)
- Decay is exponential, f = 0.5^((s−S)/T) with T = 5000 steps (20B tokens). The stable stage uses max LR 0.01 and batch 3.93M tokens — [MiniCPM (HTML)](https://arxiv.org/html/2404.06395v3)
- With WSD, a 0.036B model matches a 0.17B model at ~4x training compute, saving ~5x inference compute per call — [MiniCPM (HTML)](https://arxiv.org/html/2404.06395v3)

**MiniCPM: "wind tunnel" hyperparameter search with muP**
- Best settings: scale_depth=1.4, scale_emb=12, init_std=0.1, lr=0.01, searched on a 0.009B model with 0.09B tokens (10N) — [MiniCPM (HTML)](https://arxiv.org/html/2404.06395v3)
- Optimal batch size: bs = 1.21×10⁹ / L^6.24, where L is C4 loss — [MiniCPM (HTML)](https://arxiv.org/html/2404.06395v3)
- The optimal LR stayed ~0.01 from 0.04B to 0.5B and was confirmed at 2.1B — [MiniCPM (HTML)](https://arxiv.org/html/2404.06395v3)

**MiniCPM: data-to-model ratio**
- The compute-optimal ratio averages ~192 tokens/param, against Chinchilla's 20. The authors' rough estimate for Llama 2 is 70–100 — [MiniCPM (HTML)](https://arxiv.org/html/2404.06395v3)

**MiniCPM: architecture**
- Deep-thin with shared input/output embeddings:
  - 1.2B: 52 layers, d=1536, FFN 3840, head dim 64, 24 Q / 8 KV heads, 73,440 vocab, 1.1T tokens.
  - 2.4B: 40 layers, d=2304.
  - Source: [MiniCPM (HTML)](https://arxiv.org/html/2404.06395v3)

**MiniCPM: high-quality and SFT data in the decay phase** — [MiniCPM (HTML)](https://arxiv.org/html/2404.06395v3)

| Model | Comparison | C-Eval | CMMLU | MATH | GSM8K |
|---|---|---|---|---|---|
| 2.4B | A-2 vs A-1 | 52.6 vs 40.0 | 51.1 vs 41.5 | — | 42.3 vs 27.7 |
| small ablation | B-3 vs B-2 | 49.1 vs 41.2 | 46.8 vs 42.0 | 10.5 vs 7.3 | 31.8 vs 34.4 (did not improve) |

**Hägele et al. (2024), constant LR + cooldown**
- Cooldown benefit plateaus at ~20% of steps. For a 124M model, the cooldown beats cosine at ~10–20% — [Hägele et al. (HTML)](https://arxiv.org/html/2405.18392v3)
- 1-sqrt cooldown consistently beats linear — [Hägele et al. (HTML)](https://arxiv.org/html/2405.18392v3)
- Results versus cosine:
  - 210M: almost identical loss.
  - 1B on 100B tokens: 46.26 (cosine) vs 46.23 (1-sqrt, 20% cooldown).
  - 1B on 460B tokens: 48.03 vs 47.91 (5% cooldown).
  - Source: [Hägele et al. (HTML)](https://arxiv.org/html/2405.18392v3)
- Stochastic weight averaging helps constant-LR runs but doesn't reach an explicit cooldown. Windows ≤2,500 steps worked best — [Hägele et al. (HTML)](https://arxiv.org/html/2405.18392v3)
- Scaling-law studies need about half the FLOPs — [Hägele et al. (HTML)](https://arxiv.org/html/2405.18392v3)

**SmolLM2 and the speedrun**
- SmolLM2 135M/360M used WSD with 20% decay and peak LR 3e-3. The 1.7B used 10% decay and peak 5e-4 — [SmolLM2 (HTML)](https://arxiv.org/html/2502.02737)
- The speedrun uses a 0.45 cooldown fraction and decays the LR to 0.1x, not to zero — [modded-nanogpt README](https://github.com/KellerJordan/modded-nanogpt)

### Inferences
- For Agathe, WSD fits the rental pattern:
  - Run the stable phase in chunks across rental sessions and save stable checkpoints to the `agavus-training` disk.
  - Branch a short cooldown (10–20%) whenever an evaluable model is needed.
  - Extend the run later without restarting, which a cosine schedule can't do without waste.
- The decay phase is the natural place for the highest-quality Portuguese data, such as curated legal text or the anonymized DJEN export allowed by `docs/llm-lab.md`.
- The decay phase can also hold SFT-style dialogue, but keep the memorization lessons from recent lab commits in mind.

### Gaps
- MiniCPM's 192 tokens/param comes from its own fit, data and muP setup. It doesn't generalize as a constant.

## 4. muP / u-muP for hyperparameter transfer at small scale

### Takeaway
muP lets you tune LR and init on a tiny proxy (MiniCPM used 9M params on 90M tokens) and transfer them to
models 10–200x larger. u-muP simplifies this to a near 1D LR sweep and keeps tensors FP8-friendly. For a
single-developer project, the practical value is tuning on a ~10–30M proxy before 350M/1B runs.

### Cited Findings
- MiniCPM's muP transfer is in §3: tuned on 0.009B, LR ~0.01 stable from 0.04B to 2.1B — [MiniCPM (HTML)](https://arxiv.org/html/2404.06395v3)
- u-muP (Graphcore, ICLR 2025) combines muP with Unit Scaling and drops the "base shape" and init-scale hyperparameters — [u-μP (arXiv)](https://arxiv.org/html/2407.17465v3)
  - Independent 1D sweeps work, and LR-only sweeps reach near-optimal loss.
  - u-muP matches or beats muP.
  - The best LR at width 256 stays near-optimal at width 4096.
  - Most matmuls run in FP8 with a plain cast and minimal degradation.
  - It fixes a muP embedding-LR scaling flaw.
  - Its motivation: standard muP often fails to transfer well for Llama-style models.

### Inferences
- If Agathe moves to Muon, much of muP's LR-transfer motivation is covered by the RMS-matched rule (§2), which reuses AdamW LR and WD across shapes. Still validate with a 2–3 point LR sweep at each new size.

### Gaps
- I didn't read u-muP's quantitative tables, and found no study combining muP or u-muP with Muon at 100M–1B.

## 5. Optimal tokens per parameter, over-training, and depth vs width below 1B

### Takeaway
Chinchilla's ~20 tokens/param is compute-optimal for training cost only. Small models meant for deployment
are now trained at hundreds to tens of thousands of tokens/param, and keep improving. Below 1B, deep-thin
models (~30 layers at 125M) beat wide-shallow ones, and tied embeddings cost almost nothing.

### Cited Findings
**Reference ratios**
- Chinchilla: ~20 tokens/param, as cited by MiniCPM — [MiniCPM (HTML)](https://arxiv.org/html/2404.06395v3)
- MiniCPM's own fit is ~192 — [MiniCPM (HTML)](https://arxiv.org/html/2404.06395v3)

**SmolLM2**
- Tokens: 135M on 2T, 360M on 4T, 1.7B on ~11T. That is ≈14,800, 11,100 and 6,500 tokens/param (my calculation) — [SmolLM2 (HTML)](https://arxiv.org/html/2502.02737)
- Small models are "more sensitive to noise". The FineWeb-Edu classifier was the best filter for 135M/360M — [SmolLM2 (HTML)](https://arxiv.org/html/2502.02737)
- The 1.7B used 256 H100s, about 1e23 FLOPs and ~$250k in total compute — [SmolLM2 (HTML)](https://arxiv.org/html/2502.02737)

**MobileLLM (Meta, 2024)**
- 125M config: 30 layers, d=576, 9 heads / 3 KV heads, FFN 1536 — [MobileLLM (HTML)](https://arxiv.org/html/2402.14905)
- 350M config: 32 layers, d=960, 15/5 heads, FFN 2560 — [MobileLLM (HTML)](https://arxiv.org/html/2402.14905)
- Ablation gains — [MobileLLM (HTML)](https://arxiv.org/html/2402.14905)

| Change (125M unless stated) | Effect on average accuracy |
|---|---|
| Deep-thin 30 layers vs 12 layers × 768 | 44.8 vs 43.9 |
| SwiGLU vs ReLU | +1.3 (42.6→43.9) |
| Tied embeddings | saves 16M params (11.8%), costs 0.2 points |
| GQA | +0.4 |
| Immediate block-wise layer sharing, 125M | +0.7 (46.3→47.0), no extra params |
| Immediate block-wise layer sharing, 350M | +0.8 (51.3→52.1), no extra params |

- Training: final models on 1T tokens (480k iterations), exploration runs on 0.25T, on 32 A100s with Adam, LR 2e-3 cosine, WD 0.1 — [MobileLLM (HTML)](https://arxiv.org/html/2402.14905)
- Knowledge distillation was 2.6–3.2x slower with no accuracy gain — [MobileLLM (HTML)](https://arxiv.org/html/2402.14905)

**MobileLLM-R1 (Meta, 2025; ICLR 2026)**
- ~2T tokens of high-quality data are enough. Resampled to 4.2T total pretraining tokens: two 2T phases, then two 100B mid-training phases. That is 11.7% of Qwen3's 36T — [MobileLLM-R1 (arXiv)](https://arxiv.org/html/2509.24945v1)
- MobileLLM-Pro is a 1B on-device model with 128k context. Its token count wasn't found in the search snippets — [MobileLLM-Pro (arXiv)](https://arxiv.org/pdf/2511.06719v1)

### Inferences
- Agathe at 100.7M is already roughly MobileLLM-sized. Its 60k-step / 2.9 h run, at about 95–130k tok/s for a ~100M model on a 4090, would be ~1.0–1.4B tokens, roughly 10–14 tokens/param. That is below Chinchilla.
- The step×batch product should be confirmed from the run logs. If the inference holds, Agathe is heavily under-trained compared with every modern small model.
- Budget pointers for Agathe:
  - Prefer more tokens for the 100M model, or depth over width at the same parameter count, over a jump to 1B.
  - Within budget, 100M on 10–30B tokens (100–300 tokens/param) is the realistic regime (§9).
- With a 32k vocab, the embedding matrix is a large share of 100M parameters: 32k × d, e.g. d=768 gives ~24.6M. MobileLLM's results support keeping it tied and spending parameters on depth (~24–32 layers at d≈512–640).

### Gaps
- The full MobileLLM-R1 and MobileLLM-Pro architecture tables weren't read.
- The Chinchilla primary paper wasn't fetched this session; its figure is cited via MiniCPM.

## 6. Data repetition limits (Muennighoff et al. 2023) and small Portuguese corpora

### Takeaway
Up to ~4 epochs is almost as good as fresh data. Returns decay with a half-life of ~15 repetitions and
vanish around 16 epochs. When data-constrained, spend compute on more epochs before more parameters.
Mixing up to 50% code roughly doubles effective tokens without hurting natural language.

### Cited Findings
- More than 400 runs, 10M to 9B params, up to 900B tokens — [Muennighoff et al. (HTML)](https://arxiv.org/html/2305.16264)
- At 8.7B params, 4 epochs over 44B unique tokens ends only ~0.5% higher in val loss than 1 epoch over 178B unique tokens — [Muennighoff et al. (HTML)](https://arxiv.org/html/2305.16264)
- Effective data: D′ = U + U·R*_D·(1 − e^(−R/R*_D)), with R*_D ≈ 15.4 ("~16 epochs") and R*_N ≈ 5.3 for excess parameters. Excess parameters lose value faster than repeated data — [Muennighoff et al. (HTML)](https://arxiv.org/html/2305.16264)
- Models trained 44 epochs can see loss rise mid-training — [Muennighoff et al. (HTML)](https://arxiv.org/html/2305.16264)
- In the data-constrained regime, the compute-optimal model at 9.3e21 FLOPs has ~27% fewer params than Chinchilla suggests, and performs better — [Muennighoff et al. (HTML)](https://arxiv.org/html/2305.16264)
- Code mixing:
  - Up to 50% Python (42B of 84B) causes no natural-language degradation and gives ~2x effective tokens.
  - Beyond 50%, natural-language performance drops.
  - Doubling data with code and then running 4 epochs gives ~8x tokens, expected to perform like 8x unique data.
  - Source: [Muennighoff et al. (HTML)](https://arxiv.org/html/2305.16264)
- Filtering and deduplication:
  - Perplexity filtering helps on noisy data.
  - Deduplication didn't improve downstream results, but may reduce memorization.
  - Source: [Muennighoff et al. (HTML)](https://arxiv.org/html/2305.16264)
- MobileLLM-R1 resampled ~2T high-quality tokens to 4.2T, about 2 epochs — [MobileLLM-R1](https://arxiv.org/html/2509.24945v1)
- SmolLM2-1.7B's 11T was roughly two epochs over its datasets — [SmolLM2 (HTML)](https://arxiv.org/html/2502.02737)

### Inferences
- With U unique Portuguese tokens, plan up to ~4U training tokens at near-full value and ~4–16U at diminishing value. Effective data saturates near U(1+15.4) ≈ 16U.
  - Example: a 2.5B-token Portuguese corpus supports ~10B tokens of near-fresh training. That suits a 100M model at ~100 tokens/param.
  - Going to 1B params would need ~25–50B effective tokens, which would require ≥10–20 epochs. That regime is wasteful.
- Code or other-language augmentation (≤50%) is the paper's sanctioned way to stretch a small corpus.
- Legal-domain repetition has a privacy dimension. Repeated rare strings (names, case numbers) are more likely to be memorized, so the anonymization and scan filters in `docs/llm-lab.md` §3 matter more as epochs rise. This is consistent with the recent "stop SFT from memorizing" commit.

### Gaps
- No primary study found on repetition limits specifically for Portuguese or for models ≤100M. Muennighoff's fits span 10M–9B, but most headline results are at billions of params.

## 7. Multi-token prediction (MTP) at small scale

### Takeaway
In Meta's study, MTP with 4 independent heads hurts models ≤0.6B and helps only from ~1.3B (MBPP) or
~3–7B (HumanEval). DeepSeek-V3's sequential D=1 MTP helped at 15.7B MoE. The modded-nanogpt speedrun did
adopt an MTP variant at 124M, about 2.4% off record time, so a carefully weighted or annealed auxiliary
variant can help even at 124M. Treat MTP as low priority for Agathe.

### Cited Findings
**Gloeckle et al. (2024)**
- "Multi-token prediction models are worse than the baseline for small model sizes, but outperform the baseline at scale" — [Gloeckle et al. (HTML)](https://arxiv.org/html/2404.19737)
- n=4 vs n=1 results by size — [Gloeckle et al. (HTML)](https://arxiv.org/html/2404.19737)

| Size | MBPP@1 (n=1 / n=4) | HumanEval@1 (n=1 / n=4) |
|---|---|---|
| 0.3B | 1.8 / 1.0 | 1.9 / 1.2 |
| 0.6B | 4.7 / 3.0 | 2.9 / 2.7 |
| 1.3B | 6.8 / 7.4 | 4.6 / 4.8 |
| 3B | 11.1 / 12.7 | 7.2 / 7.2 |
| 13B | 26.0 / 30.5 | 14.1 / 15.8 |

- Training overhead: 1.22x slower at 0.3B, 1.07–1.09x at 6.7–13B — [Gloeckle et al. (HTML)](https://arxiv.org/html/2404.19737)
- Inference: up to 3x faster with self-speculative decoding — [Gloeckle et al. (HTML)](https://arxiv.org/html/2404.19737)
- Running heads sequentially cuts peak memory from O(nV+d) to O(V+d) — [Gloeckle et al. (HTML)](https://arxiv.org/html/2404.19737)

**DeepSeek-V3**
- MTP depth D=1. Loss weight λ is 0.3 for the first 10T tokens, then 0.1. MTP modules are discarded at inference — [DeepSeek-V3 (HTML)](https://arxiv.org/html/2412.19437)
- Ablation on the small MoE (2.4B active / 15.7B total, 1.33T tokens): MMLU +3.3, HumanEval +6.1, GSM8K +6.0, NaturalQuestions −0.4 — [DeepSeek-V3 (HTML)](https://arxiv.org/html/2412.19437)
- Ablation on the large MoE (228.7B): HumanEval +9.2, MMLU −0.9 — [DeepSeek-V3 (HTML)](https://arxiv.org/html/2412.19437)

**Speedrun**
- Record 53, "Multi-token prediction" (2.037→1.988 min, 124M) — [modded-nanogpt README](https://github.com/KellerJordan/modded-nanogpt)
- Record 88, "Prefix token prediction auxiliary loss" — [modded-nanogpt README](https://github.com/KellerJordan/modded-nanogpt)
- Medium track record 16, "Smear-MTP" — [modded-nanogpt README](https://github.com/KellerJordan/modded-nanogpt)

### Inferences
- The two lines of evidence conflict at small scale. Gloeckle measured code benchmarks with a fixed n=4 and equal weights. The speedrun measured val loss with a tuned auxiliary.
- A safe experiment for Agathe is a D=1 auxiliary head with a small weight (≈0.1–0.3) that decays to 0, evaluated only on next-token val loss after cooldown.
- That experiment is optional, far below Muon or data quality in priority.

### Gaps
- Exact speedrun MTP formulation not read.
- No sub-1B MTP study on natural-language (non-code) benchmarks found.

## 8. Other techniques: packing/document masking, end-of-training annealing, z-loss, grad accumulation, torch.compile, attention kernels

### Takeaway
Document-masked packing is a measurable quality win and a large speedrun win. Annealing or mid-training on
high-quality data under a decaying LR gives the biggest cheap benchmark gains (Llama 3: +24% GSM8K at 8B).
torch.compile and FlexAttention are the standard single-GPU throughput tools. Expect recompiles when sequence
or window lengths change.

### Cited Findings
**Document masking on packed sequences**
- Zhao et al. (ACL 2024): plain causal masking over packed chunks lets unrelated documents interfere and hurts LM and downstream quality. Intra-document masking "significantly" improves performance at some efficiency cost (implemented with FlashAttention-2) — [Zhao et al.](https://arxiv.org/abs/2402.13991)
- Zhao et al.: BM25-based grouping of related documents gave +11.6% in-context learning, +9.8% memorization and +7.2% context utilization — [Zhao et al.](https://arxiv.org/abs/2402.13991)
- KORMo saw a smaller effect: 44.48% vs 43.38% average — [KORMo](https://arxiv.org/pdf/2510.09426)
- Speedrun: switching dense 1024-ctx attention to 64K-ctx FlexAttention with document masks took the record from 7.2 to 5.03 min. Aligning batch starts with EoS helped later — [modded-nanogpt README](https://github.com/KellerJordan/modded-nanogpt)

**Annealing and mid-training on high-quality data**
- Llama 3: annealing on small amounts of high-quality code and math raised Llama 3 8B's GSM8K by 24.0% and MATH by 6.4% — [Llama 3 paper](https://arxiv.org/pdf/2407.21783)
- Llama 3 also uses annealing to test datasets: a 50%-trained 8B is annealed linearly to 0 on 40B tokens — [Llama 3 paper](https://arxiv.org/pdf/2407.21783)
- OLMo 2's Dolmino Mix 1124 mid-training (high-quality web, peS2o, Wikipedia, FLAN, Stack Exchange, math) runs under a decaying LR, in 50B, 100B and 300B variants — [OLMo 2 paper](https://arxiv.org/pdf/2501.00656)
- MiniCPM's decay-phase gains are in §3 — [MiniCPM (HTML)](https://arxiv.org/html/2404.06395v3)

**Gradient accumulation and batch size**
- 2x4090 replication: 262,144 tokens/step from 32 × 2 GPUs × 1024 × 4 accumulation steps. Larger batches via accumulation lowered tok/s somewhat — [Tyler Romero worklog](https://www.tylerromero.com/posts/nanogpt-speedrun-worklog/)
- The speedrun later reduced batch size and added a batch-size schedule as wins — [modded-nanogpt README](https://github.com/KellerJordan/modded-nanogpt)
- MiniCPM's optimal-batch formula is in §3 — [MiniCPM (HTML)](https://arxiv.org/html/2404.06395v3)

**torch.compile and attention kernels**
- First compile costs ~7 min. PyTorch upgrades alone gave records: 2.5 → 13.1→12.0 min, and later 2.9, 2.10 — [modded-nanogpt README](https://github.com/KellerJordan/modded-nanogpt)
- Single-4090 port: progressive windows cause recompile spikes. FlexAttention gives "near-FlashAttention speeds" — [nanoGPT_1GPU_SPEEDRUN](https://github.com/Deveraux-Parker/nanoGPT_1GPU_SPEEDRUN); [Tyler Romero worklog](https://www.tylerromero.com/posts/nanogpt-speedrun-worklog/)

**z-loss**
- DeepSeek-V3's visible text doesn't mention z-loss — [DeepSeek-V3 (HTML)](https://arxiv.org/html/2412.19437)
- The speedrun stabilizes logits with tanh softcapping (30→15) instead — [modded-nanogpt README](https://github.com/KellerJordan/modded-nanogpt)

### Inferences
- For Agathe's legal corpus of many short documents, document masking is likely worth more than in FineWeb. Padding-free packing plus a document mask in FlexAttention removes both padding waste and cross-document leakage.
- A practical recipe: run WSD, then a decay of 10–20% of tokens on the best Portuguese/legal subset plus a small amount of instruction-formatted data, then SFT.

### Gaps
- z-loss primary evidence (PaLM's 1e-4 z-loss, and its use in OLMo 2) wasn't verified this session.
- No 4090-specific benchmarks of FA2 vs SDPA vs FlexAttention found.

## 9. Throughput, memory limits, and compute and cost estimates on one RTX 4090

### Takeaway
Plan on roughly 55–80 TFLOP/s of effective bf16 training throughput (33–48% MFU of 165 TFLOPS). That gives
~90–130k tok/s at 100M, ~26–38k tok/s at 350M and ~9–13k tok/s at 1B. At R$6/h:

- 100M on 10B tokens: ~21–30 h, about R$125–180.
- 350M on 10B tokens: ~73–106 h, about R$440–640.
- 1B on 10B tokens: ~208–303 h, about R$1.25–1.8k.
- 1B on 30B tokens: ~R$3.7–5.5k, beyond the stated budget.

FP8 linears (Ada supports them via torchao) can add ~1.3–1.5x throughput.

### Cited Findings
**4090 peak and measured throughput**
- RTX 4090 peak: 165.2 TFLOPS FP16/BF16 tensor with FP32 accumulate, dense (330.4 sparse). The listing shows 660.6 for FP8 with FP32 accumulate — [Vast.ai RTX 4090 spec](https://vast.ai/pricing/gpu/RTX-4090)
- One user measured only ~330–340 TFLOPS FP8 with cuBLASLt against the whitepaper's 660, so effective FP8 peak is ~2x bf16, not 4x — [NVIDIA dev forum](https://forums.developer.nvidia.com/t/ada-geforce-rtx-4090-fp8-cublaslt-performance/250737.md)
- Measured 124M throughput: 188–221k tok/s on 2x4090 in bf16, about 94–110k per GPU — [Tyler Romero worklog](https://www.tylerromero.com/posts/nanogpt-speedrun-worklog/)
- Measured with torchao FP8 on 1x4090: ~130–163k tok/s — [nanoGPT_1GPU_SPEEDRUN](https://github.com/Deveraux-Parker/nanoGPT_1GPU_SPEEDRUN)

**Reference costs**
- llm.c on one GPU takes ~8x longer than on an 8-GPU node ("8 days instead of 1") — [llm.c discussion #677](https://github.com/karpathy/llm.c/discussions/677)
- SmolLM2's total compute was ~$250k, far beyond this budget — [SmolLM2 (HTML)](https://arxiv.org/html/2502.02737)

### Inferences
**Compute estimates**
- Method: C = 6·N·D. "Optimistic" uses 80 TFLOP/s effective (≈48% MFU, matching the measured 124M rate). "Conservative" uses 55 TFLOP/s (≈33%), which allows for longer context, activation checkpointing at 1B and dataloader stalls. Attention FLOPs are excluded; at seq 2048 add roughly 10–25% for 100–350M models.

| Model | Tokens/s (opt / cons) | 3B tokens | 10B tokens | 30B tokens |
|---|---|---|---|---|
| 100M | 133k / 92k | 6.3–9.1 h (R$38–55) | 21–30 h (R$125–182) | 63–91 h (R$375–545) |
| 350M | 38k / 26k | 22–32 h (R$131–191) | 73–106 h (R$437–636) | 219–318 h (R$1.3–1.9k) |
| 1B | 13.3k / 9.2k | 63–91 h (R$375–545) | 208–303 h (R$1.25–1.8k) | 625–909 h (R$3.75–5.45k) |

**Fit with Agathe's history**
- The 2.9 h, 60k-step run is consistent with ~1–1.4B tokens at 100M, but the batch size should be checked in the logs.

**Memory for 1B on 24 GB**
- AdamW mixed precision (fp32 master + fp32 grads + 2 fp32 moments) costs 16 B/param, i.e. 16 GB for 1B before activations. That is tight but feasible with micro-batch 1–4, activation checkpointing (~+33% compute) and fused cross-entropy (vocab logits are big).
- bf16 params and grads with fp32 moments cost ~12 B/param. Muon's single momentum buffer saves a further ~4 B/param on matrices.
- 350M fits comfortably (~6 GB of states).

**FP8**
- Torchao FP8 linears gave ~1.3–1.5x tok/s at 124M. The speedrun now uses FP8 widely on H100.
- On a 4090, FP8 is an option after the bf16 recipe is stable. Watch the loss curve, since small models have small matrices where FP8 gains are lower.

**Budget conclusion (tens to low thousands of R$)**
1. Highest value: 100M–350M trained on 10–30B tokens with Muon, WSD, document masking and a high-quality decay phase.
2. Ablations at 100M on ~1–2B tokens cost R$20–60 each.
3. A 1B model is affordable only at ~3–10B tokens (3–10 tokens/param, under-trained). It would also exceed what a small Portuguese corpus supports under the repetition limits in §6.

### Gaps
- No primary measured tokens/s for 350M or 1B training on a single 4090 found. The numbers above are 6ND extrapolations from measured 124M rates.
- The NVIDIA Ada whitepaper PDF wasn't opened. The peak figures come from a secondary spec table and a forum post.
- Rental R$/h will vary. Hours include no allowance for restarts, evaluation or compile time (~7 min per compile).
