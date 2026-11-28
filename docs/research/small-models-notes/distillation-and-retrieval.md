# Distillation and retrieval/grounding for small from-scratch LMs (Agathe, ~100M)

Scope: (a) distilling a large teacher into a small from-scratch student when the teacher is only a
text chat API (Maritaca Sabiá S5); (b) how retrieval and grounding/citation training let small models
match larger ones on knowledge-heavy tasks; and what that means for a 100M Qwen-style model on a
single RTX 4090.

Marking convention: **[fetched]** = numbers read from the primary page during this research session
(Nov 2026). **[abstract, recalled]** = well-known headline figure from the paper's abstract, cited to
the primary URL but not re-fetched this session (report writer should treat it as reliable but
verify it if it becomes load-bearing). Year of each result given; anything pre-2025 is "older".

---

## Q1. Distillation when the teacher is text-only (sequence-level vs token/logit KD; logprob availability; open logit teachers)

### Takeaway
With a text-only API the only available signal is sequence-level KD (train on teacher-written text).
It works well for task/SFT data but is the *weakest* KD variant for general pretraining. Real logit
KD needs an open-weights teacher run offline, ideally sharing the student's tokenizer. Maritaca's
documentation does not mention `logprobs` anywhere, so assume it is unsupported until tested.

### Cited Findings
- **Sequence-level KD (Kim & Rush 2016, older):** the student is trained on the teacher's beam-search
  outputs and needs only teacher *text*. The best student ran ~10x faster than its state-of-the-art
  NMT teacher with little loss, and needed no beam search at test time. **[abstract, recalled]** —
  [arXiv 1606.07947](https://arxiv.org/abs/1606.07947)
- **SeqKD vs token-level KD in pretraining from scratch (MiniPLM, ICLR 2025)** **[fetched]**. Teacher
  was Qwen-1.5 1.8B; students of 200M/500M/1.2B were trained from scratch on ≤50B Pile tokens.
  Average zero-shot accuracy over 9 tasks:
  - 200M: No-KD 39.9 / Vanilla (token) KD 39.9 / SeqKD 39.7 / MiniLLM 39.0 / MiniPLM 41.3
  - 500M: 43.2 / 43.6 / 42.3 / 41.5 / 44.8
  - 1.2B: 44.9 / 45.4 / 44.3 / 43.6 / 46.6
  - So SeqKD came out *below* no-KD at every size, and token-level forward-KL KD helped only
    marginally. MiniPLM + Vanilla KD reached 48.1 at 1.2B. — [arXiv 2410.17215](https://arxiv.org/html/2410.17215v3)
- **MiniPLM's "Difference Sampling"** **[fetched]** is an offline method that needs teacher
  *probabilities of documents*, not generation. It scores each document by log(p_teacher(x)/p_ref(x)),
  using a small (104M) reference LM trained on 5B tokens, and keeps the top documents (100B → 50B
  tokens).
  - It matched Vanilla KD at 500M with 2.2x less compute and cut the data requirement by 2.4x.
  - It works across model families: a Qwen teacher improved a 212M Llama-3.1-architecture student
    from 41.0 to 41.8.
  - It needs teacher log-likelihoods, so an open-weights teacher, not a chat API. — [arXiv 2410.17215](https://arxiv.org/html/2410.17215v3)
- **Pre-training distillation design space (Peng et al., ACL 2025)** **[fetched via search snippet]**.
  Teacher GLM-4-9B (~150k vocab). Stored logits were truncated with top-p=0.95 then top-k (k=50
  best), which cut storage ~4,000x to ~15 TB. The choice of p/k mattered little. The best
  temperature was τ≈0.5, with a +2.7% relative gain over the LM-loss baseline; τ=5 gave −0.1%.
  Larger students benefit more, and a larger teacher is not necessarily better. — [arXiv 2410.16215](https://arxiv.org/html/2410.16215v1); [ACL 2025](https://aclanthology.org/2025.acl-long.181)
- **Negative result at exactly Agathe's scale (MobileLLM, ICML 2024)** **[fetched]**. Logit KD from
  LLaMA-v2 7B gave "comparable or inferior accuracy to label-based training":
  - 125M: 43.9 (labels) vs 43.8 (labels+KD)
  - 350M: 49.1 vs 48.8
  - Training was 2.6–3.2x slower (125M: 29h → 93h; 350M: 42h → 109h).
  - The final models used 1T tokens. — [arXiv 2402.14905](https://arxiv.org/html/2402.14905v2)
- **Maritaca API surface** **[fetched]**:
  - The OpenAI-compatibility page shows base URL `https://chat.maritaca.ai/api` (chat completions at
    `/api/chat/completions`, Responses at `/api/v1/responses`), model `sabia-4`, and only the
    parameters `model`, `messages`, `max_tokens` (plus `instructions`/`input`/`max_output_tokens`/`stream`
    for Responses).
  - It does **not** mention `logprobs`, `top_logprobs`, `n`, `echo` or `seed`. — [Maritaca docs: Compatibilidade com a OpenAI](https://docs.maritaca.ai/pt/api/openai-compatibilidade)
  - The marketing page says to "select the S5 model". — [maritaca.ai/en/api](https://www.maritaca.ai/en/api/)
  - An extended web search found no Maritaca documentation of logprobs either way. — [search results incl. docs.maritaca.ai](https://docs.maritaca.ai/)
- **The OpenAI-standard logprob interface** is a boolean `logprobs` plus integer `top_logprobs` on
  Chat Completions (capped at 20 per position in OpenAI's reference) **[recalled, cap value]**.
  "OpenAI-compatible" vendors often implement only a subset. — [OpenAI Chat Completions reference](https://developers.openai.com/api/reference/resources/chat/subresources/completions/index.html); [OpenAI cookbook: using logprobs](https://developers.openai.com/cookbook/examples/using_logprobs)
- Even with top-20 logprobs, an API returns only a sparse slice of a ~150k vocabulary in the
  *teacher's* tokenization. A student with a different tokenizer needs cross-tokenizer KD, e.g. the
  Universal Logit Distillation loss. **[recalled]** — [arXiv 2402.12030](https://arxiv.org/abs/2402.12030)
- **Open teachers that can give full logits offline:**
  - Gemma 2/3: Google distilled these internally, so the weights are usable as teachers. — [Gemma 2 report](https://arxiv.org/html/2408.00118v3)
  - Llama 3.1 8B/70B: Meta used these as logit teachers for 3.2 1B/3B. — [PyTorch torchtune blog](https://pytorch.org/blog/llama-into-torchtune/)
  - Qwen-1.5 1.8B: the MiniPLM teacher. — [MiniPLM](https://arxiv.org/html/2410.17215v3)
  - GLM-4-9B: the Peng et al. teacher. — [arXiv 2410.16215](https://arxiv.org/html/2410.16215v1)

### Inferences
- Treat Sabiá S5 as a **text-only teacher**. Use it for sequence-level KD of *task data*: grounded
  Q→quoted-answer dialogues, synthetic queries for retrieval, refusal examples. Do not use it to
  "distill knowledge" into pretraining.
  - MiniPLM shows SeqKD in pretraining can be worse than no KD.
  - MobileLLM shows even full logit KD gives ~0 at 125M/350M.
- If logit KD is wanted anyway, the feasible route on one 4090 (24 GB) is an **open teacher run
  offline**:
  - Teacher: e.g. a Qwen3/Qwen2.5 or Gemma model that fits in bf16 on 24 GB.
  - Store top-k≈50 logits at τ≈0.5 (Peng et al.).
  - Simplest is to adopt the teacher's tokenizer; otherwise use ULD-style cross-tokenizer loss.
  - Expected gain at 100M is small (+0 to +1.4 points per MiniPLM and MobileLLM).
- MiniPLM's Difference Sampling is the most attractive "teacher during pretraining" method here.
  - It is a *data-selection* pass: one offline teacher scoring pass, no tokenizer alignment, and the
    corpus is reusable across students.
  - It would rank the legal corpus by "what the teacher knows that a tiny reference model doesn't".
- Since this is a firm owner decision, note that none of these techniques imports pretrained
  weights into Agathe: logits and data selection are training signals.

### Gaps
- A direct test (`logprobs: true, top_logprobs: 5`) against `chat.maritaca.ai/api/chat/completions`
  is needed. The docs neither confirm nor deny support. The full API reference page returned 404
  at the URLs tried.
- Sabiá S5 pricing per token was not found. A cost estimate for N million teacher tokens is
  therefore unavailable.

---

## Q2. MiniLLM, DistiLLM, GKD, Gemma 2/3, Llama 3.2, Minitron, DistilBERT: what each requires and the gains reported

### Takeaway
The strongest LLM-distillation results (MiniLLM, GKD, DistiLLM, Gemma 2, Llama 3.2, Minitron) all
need teacher *probabilities*, and Minitron also needs teacher *weights*. On-policy methods (GKD,
MiniLLM) need the teacher to score student samples. A text-only API cannot provide that, except
as an LLM-judge reward.

### Cited Findings
- **MiniLLM (Gu et al., ICLR 2024)** replaces forward KL with **reverse KL**, so the student does not
  over-weight low-probability teacher regions. The method scales across student families from 120M
  to 13B. It needs teacher token probabilities on student-generated sequences. — [ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/8ac015d409635f196f9e3e9dcfb9a94e-Abstract-Conference.html); [arXiv 2306.08543](https://arxiv.org/html/2306.08543)
  - In MiniPLM's *pretraining* comparison, MiniLLM was the worst method (200M: 39.0 vs no-KD 39.9).
    — [MiniPLM](https://arxiv.org/html/2410.17215v3)
- **DistiLLM (Ko et al., ICML 2024)** uses a skew-KL loss plus adaptive off-policy use of
  student-generated outputs. It reports up to 4.3x training speedup, and 2.5–4.3x versus recent KD
  including MiniLLM, per the v1 PDF. The final-version figure is unconfirmed. — [arXiv 2402.03898](https://arxiv.org/html/2402.03898v2); [PMLR v235](https://proceedings.mlr.press/v235/ko24c.html)
- **GKD / on-policy distillation (Agarwal et al., ICLR 2024)** trains on student-generated sequences
  with teacher token-level feedback and a choice of divergence (forward KL, reverse KL, JSD). — [arXiv 2306.13649](https://arxiv.org/html/2306.13649v3)
  - Averaged over T5 students, it gave relative gains over the initial student of 2.1x
    (summarization), 1.7x (translation) and 1.9x (arithmetic reasoning), compared with baseline KD.
  - Task-agnostic: +2% BBH, +1% MMLU absolute.
  - On XSum, on-policy GKD with 5% of the data and no ground-truth summaries beat supervised KD
    trained on the full data.
  - Divergence choice trades quality against diversity.
- **Gemma 2 (2024)** **[fetched]**:
  - The 2B and 9B models were trained with distillation "instead of next token prediction" on 2T
    and 8T tokens; the 27B was trained from scratch on 13T. The 2B/9B token counts are ">50x the
    compute-optimal quantity".
  - Ablation (Table 6): a 2B model trained for 500B tokens with a 7B teacher averaged **67.7
    distilled vs 60.3 from scratch** over 3 benchmarks.
  - Table 7 perplexity with a 7B teacher (scratch → distilled): 200M 23 → 21, 400M 19 → 17,
    1B 17 → 15.
  - The report does not say how logits were stored or sampled. — [arXiv 2408.00118](https://arxiv.org/html/2408.00118v3)
- **Llama 3.2 1B/3B (Sept 2024):** structured one-shot pruning from Llama 3.1 8B, then logits from
  Llama 3.1 8B and 70B used as token-level targets during pretraining. — [Meta blog](https://ai.meta.com/blog/llama-3-2-connect-2024-vision-edge-mobile-devices/); [PyTorch torchtune blog](https://pytorch.org/blog/llama-into-torchtune/)
- **Minitron (NVIDIA, 2024):** prune a trained teacher (width/depth), then distill. Best practice:
  use logit-only distillation when depth is not reduced much. This requires **teacher weights**, so
  it is inapplicable to a from-scratch architecture. — [NVIDIA blog: Llama-3.1-Minitron 4B](https://developer.nvidia.com/blog/how-to-prune-and-distill-llama-3-1-8b-to-an-nvidia-llama-3-1-minitron-4b-model); [arXiv 2408.11796](https://arxiv.org/html/2408.11796v1)
  - The original Minitron paper reports up to 40x fewer training tokens than training from scratch
    and ~1.8x compute savings for the model family. **[abstract, recalled]** — [arXiv 2407.14679](https://arxiv.org/abs/2407.14679)
- **DistilBERT (2019, older):** 40% smaller, 60% faster, retains 97% of BERT's language
  understanding. It used teacher soft targets (logits) plus cosine hidden-state loss, and was
  initialized from teacher layers. **[abstract, recalled]** — [arXiv 1910.01108](https://arxiv.org/abs/1910.01108)

### Inferences
- With a text-only teacher, the on-policy idea survives only as **"teacher as judge"**: generate
  student answers, have Sabiá grade or correct them, then train on the corrections (SFT) or on the
  preferences (DPO-style). This is a weak cousin of GKD with no token-level signal.
- Gemma 2's +7.4-point ablation is the strongest evidence for pretraining distillation. But it was
  2B with a 7B teacher on 500B tokens, which is orders of magnitude beyond a 4090 budget. MobileLLM
  at 125M/350M found ~0 gain.

### Gaps
- No public numbers were found for Gemma 3 1B/270M distillation gains specifically.
- MiniLLM's per-benchmark numbers (Rouge-L on Dolly etc.) were not retrieved.

---

## Q3. Distillation during pretraining from scratch at 100M–1B: evidence and teacher tokens needed

### Takeaway
The evidence is mixed and scale-dependent. Gains of +1–2 points (MiniPLM, 200M–1.2B, ≤50B tokens)
or a few perplexity points (Gemma 2 ablation) are real. MobileLLM found none at 125M/350M with a 7B
teacher. Logit KD needs teacher forward passes over *every* pretraining token.

### Cited Findings
- MiniPLM (200M–1.2B, 50B tokens): +1.4 to +1.7 average accuracy over no-KD via offline data
  selection. Token KD gave +0.0 to +0.5. — [arXiv 2410.17215](https://arxiv.org/html/2410.17215v3)
- Gemma 2 ablation: 200M perplexity 23 → 21 with a 7B teacher. 2B on 500B tokens: 60.3 → 67.7. — [arXiv 2408.00118](https://arxiv.org/html/2408.00118v3)
- MobileLLM: 125M 43.9 → 43.8 and 350M 49.1 → 48.8 with LLaMA-v2 7B KD, at 2.6–3.2x training
  time. — [arXiv 2402.14905](https://arxiv.org/html/2402.14905v2)
- Peng et al.: +2.7% relative at best (τ=0.5, top-p 0.95 / top-k 50). Larger students gain more.
  — [arXiv 2410.16215](https://arxiv.org/html/2410.16215v1)
- Token volumes used: Gemma 2 2B distilled on 2T tokens; MiniPLM 50B; MobileLLM final runs 1T
  (exploratory 0.25T). — sources above.

### Inferences
- "Teacher tokens needed" for logit KD equals the student's pretraining token count. Every token
  needs a teacher distribution, so the order is 10^9–10^11 teacher forward tokens for a 100M model.
  - Offline on a 4090 with an 8B teacher this is feasible only for a few billion tokens.
  - Via a paid text API it is meaningless, since the API would have to *generate* that text.
- For Agathe the cost-effective uses of a teacher are: (1) data selection (MiniPLM-style, open
  teacher); (2) synthetic *task* data (SeqKD on a few million to a few hundred million tokens of
  grounded QA). Pleias-RAG used ~9.5B tokens of synthetic RAG data (Q5).

### Gaps
- No study was found that distills specifically from a *chat API* into a from-scratch ~100M model
  and reports pretraining-level gains.

---

## Q4. Retrieval-augmented LMs (RETRO, Atlas, REALM, kNN-LM, In-Context RALM, Self-RAG, RAFT, Chain-of-Note): gains and feasibility at 100M–1B from scratch

### Takeaway
Retrieval substitutes for parameters on knowledge-heavy tasks (RETRO ≈ 25x fewer parameters;
Atlas 11B beats PaLM 540B on few-shot NQ). For a from-scratch 100M model, the feasible variants
are:
- In-Context RALM: prepend passages, no architecture change.
- RAFT-style fine-tuning with distractors and verbatim quoting.
- Chain-of-Note style refusal training.
- Optionally kNN-LM at inference.

RETRO/Atlas/REALM need retrieval-aware pretraining infrastructure beyond the budget.

### Cited Findings
- **RETRO (DeepMind 2022, older):** with a 2T-token retrieval database, a 7.5B model matches
  GPT-3/Jurassic-1 on the Pile "despite using 25x fewer parameters". It needs chunked
  cross-attention, a frozen BERT retriever and a trillion-token index. **[abstract, recalled]** — [arXiv 2112.04426](https://arxiv.org/abs/2112.04426)
- **Atlas (Meta 2022, older):** an 11B model reaches >42% on Natural Questions with 64 examples,
  beating the 540B PaLM by 3 points with 50x fewer parameters. Retriever and reader are trained
  jointly. **[abstract, recalled]** — [arXiv 2208.03299](https://arxiv.org/abs/2208.03299)
- **REALM (Google 2020, older):** retrieval-augmented pretraining, +4–16% absolute over prior SOTA on
  open-domain QA. **[abstract, recalled]** — [arXiv 2002.08909](https://arxiv.org/abs/2002.08909)
- **kNN-LM (2020, older):** interpolates the LM with nearest-neighbour next-token lookup over a
  datastore. Wikitext-103 perplexity 15.79, a 2.9-point improvement, with no extra training.
  **[abstract, recalled]** — [arXiv 1911.00172](https://arxiv.org/abs/1911.00172)
- **In-Context RALM (Ram et al., TACL 2023):** prepends retrieved documents to the input of a
  frozen LM, with no architecture change or retraining. Off-the-shelf retrievers give large LM
  gains across sizes and corpora. **[abstract, recalled]** — [arXiv 2302.00083](https://arxiv.org/abs/2302.00083)
- **Self-RAG (Asai et al., ICLR 2024):** 7B/13B models trained to emit reflection tokens (retrieve?
  relevant? supported? useful?). They outperform ChatGPT and retrieval-augmented Llama2-chat on
  open QA, reasoning and fact verification, with better long-form citation accuracy. The training
  labels came from a GPT-4-distilled critic. **[abstract, recalled]** — [arXiv 2310.11511](https://arxiv.org/abs/2310.11511)
- **RAFT (Zhang et al., 2024)** **[fetched]**. Fine-tunes on question + golden doc + distractors,
  with chain-of-thought answers that quote the doc verbatim (`##begin_quote##…##end_quote##`).
  - Training used 1 golden + 4 distractors. The golden doc was present in only P% of examples
    (P=80% given as an example; the best P varied by dataset at 40/60/100%).
  - Table 1 (Llama2-7B base):

    | Model | PubMed | HotpotQA | HuggingFace | TorchHub | TFHub |
    |---|---|---|---|---|---|
    | RAFT | 73.30 | 35.28 | 74.00 | 84.95 | 86.86 |
    | DSF+RAG | 71.6 | 4.41 | 42.59 | 82.80 | 60.29 |
    | Llama2-7B+RAG | 58.8 | 0.03 | 26.43 | 8.60 | 43.06 |
    | GPT-3.5+RAG | 71.60 | 41.5 | 29.08 | 60.21 | 65.59 |

  - Removing CoT dropped HotpotQA by 9.66 and HuggingFace by 14.93; TorchHub was slightly better
    without CoT. — [arXiv 2403.10131](https://arxiv.org/html/2403.10131v2)
- **Chain-of-Note (Yu et al., 2023):** the model writes reading notes per retrieved doc before
  answering. It gave +7.9 EM on average when all retrieved docs were noisy, and +10.5 in rejection
  rate on questions beyond the model's knowledge. **[abstract, recalled]** — [arXiv 2311.09210](https://arxiv.org/abs/2311.09210)

### Inferences
- The RAFT table shows something important: plain fine-tuning (DSF) can *hurt* when retrieval is
  added (DSF+RAG is worse than DSF on HuggingFace and TFHub). Training **with** retrieved context
  and distractors is what makes a small model use the context.
  - This matches the repo's recent "SFT memorized authored dialogues" fix. The SFT data should
    always carry passages, including distractor-only examples whose target is refusal or deferral.
- Feasible now: In-Context RALM over the existing BM25 + E5 + bge-reranker stack, plus RAFT-style
  SFT with ≥4 distractors and P≈60–80% golden. The teacher (Sabiá) writes quote-anchored targets;
  this is SeqKD on task data.
- kNN-LM is CPU-friendly at inference over a statute datastore and needs no retraining. But it
  pushes the model toward copying tokens, not toward choosing *which* article to cite, so it is
  secondary.
- Context length is a constraint: Pleias-RAG uses 4,096 tokens for 1–10 excerpts. A 100M model with
  a short context window limits the number of articles that fit.

### Gaps
- No published RETRO/Atlas-style result at ≤150M parameters trained from scratch was found.
- The exact multiplier "In-Context RALM ≈ 2–3x model size" was not verified this session.

---

## Q5. Small (100M–1B) models doing grounded QA with citations; citation training; extractive vs abstractive

### Takeaway
Pleias-RAG-350M is the closest precedent. It is a **from-scratch, open-data** base (~2T tokens of
Common Corpus) mid-trained on ~9.5B tokens of synthetic RAG data with **literal-quote citations**,
and its makers report it competitive with 4–8B models on multi-hop RAG. But independent Portuguese
legal RAG evaluation shows ≤3B general models paraphrase rather than cite (faithfulness ~0.59 vs
~0.80 at 7–8B). Citation-specific training (FRONT, RAFT) is what closes the gap.

### Cited Findings
- **Pleias-RAG-350M / 1B (Apr 2025, arXiv 2504.18225)** **[fetched]**:
  - Bases: Pleias' Dec-2024 models trained from scratch on ~2T tokens of Common Corpus (open
    data). The 1B is 1.2B parameters.
  - Mid-training data: 3,126,691 synthetic RAG examples, ≈9.47B tokens, each with 1–10 excerpts
    drawn from pools of 100k excerpts (500k for Wikipedia). Domain mix: administrative 1.2M,
    cultural heritage 0.74M, scientific 0.69M, web 0.49M.
  - Synthetic generation: queries were back-translated from seed excerpts by a fine-tuned Gemma 3
    12B. Reasoning traces were first produced by Gemma 3 27B (4k examples), then at scale by a
    fine-tuned Gemma 3 12B. This is SeqKD from a teacher, to build task data.
  - Training: ~10B tokens, just under 2 epochs, on 4 nodes × 4 H100. Loss was still dropping after
    16B tokens.
  - Citation format: `<ref>` tags containing **literal quotes** shortened to the relevant span. No
    citation-accuracy number is reported.
  - About 5% of the data had mismatched queries, to train refusals. Known weakness: when sources
    lack the answer, the model can drift to a related topic.
  - Results (text; exact scores only in figures): state of the art for its size on 2WikiMultiHopQA,
    comparable to the best 4–8B models on HotpotQA, competitive with Qwen-2.5-7B, Llama-3.1-8B and
    Gemma-3-4B. Of 864 answers that Qwen-7B and Llama-8B got wrong, 407 were solved fully or
    partially by Pleias-350M.
  - Multilingual: on HotpotQA translated into FR/IT/DE/ES, Pleias lost negligible accuracy while
    other models lost ~10–35%. Portuguese is not evaluated. Context is 4,096 tokens.
  - Source: [arXiv 2504.18225](https://arxiv.org/html/2504.18225v1); [HF model card Pleias-RAG-1B](https://huggingface.co/PleIAs/Pleias-RAG-1B)
- **Portuguese legal RAG with small models (Dutra et al., UFG, ENIAC 2025/26)** **[fetched]**:
  - Setup: four JUÁ sub-domains (Ulysses-RFCorpus legislative, JurisTCU, BR-TaxQA, NormasTCU);
    BM25 vs BGE-M3 retrieval; eight models from 1B to 31B; faithfulness judged by Llama-3.3-70B.
  - Legislative (Ulysses, n=668), faithfulness BM25 / BGE-M3:

    | Model | BM25 | BGE-M3 |
    |---|---|---|
    | Llama-1B | 0.590 | 0.547 |
    | Llama-3B | 0.585 | 0.538 |
    | Gemma-3-4B | 0.708 | 0.668 |
    | Qwen2.5-7B | 0.802 | 0.763 |
    | Qwen3-8B | 0.791 | 0.766 |
    | Ministral-8B | 0.806 | 0.764 |
    | Phi-4 14B | 0.817 | 0.790 |
    | Gemma-4-31B | 0.748 | 0.734 |

  - "Scale collapse at ≤3B": the 1B/3B models produce short outputs (ROUGE-L≈0.35) that
    **paraphrase rather than cite** retrieved evidence.
  - 7–8B models match up to 31B.
  - BM25 beats dense retrieval on legislative, judicial and regulatory text (Ulysses nDCG@10 BM25
    0.545 vs BGE-M3 0.311). Dense wins only on tax (0.710 vs 0.595).
  - NFD accent normalization gave BM25 +2.6–3.5%.
  - Whole-document dense retrieval collapses (nDCG 0.000) on ~12k-token norms, so chunking is
    required.
  - BERTScore against an oracle answer can rank faithful models low (the "BERTScore paradox").
  - Source: [SBC ENIAC PDF](https://sol.sbc.org.br/index.php/eniac/article/download/46934/46691/)
- **ALCE benchmark (Gao et al., EMNLP 2023):** measures fluency, correctness, and citation
  recall/precision via an NLI judge. Even the best models lacked complete citation support ~50% of
  the time on ELI5. **[abstract, recalled]** — [arXiv 2305.14627](https://arxiv.org/abs/2305.14627)
- **FRONT (Huang et al., Findings ACL 2024):** trains the model to first extract fine-grained
  supporting **quotes**, then generate conditioned on them. With LLaMA-2-7B it gave an average
  +14.21% citation quality across ALCE datasets, reportedly surpassing ChatGPT. Whether the gain is
  relative or absolute is unclear in the snippets seen. — [ACL Anthology](https://aclanthology.org/2024.findings-acl.838); [arXiv 2408.04568](https://arxiv.org/abs/2408.04568)
- RAFT also trains verbatim quote spans inside answers (Q4). — [arXiv 2403.10131](https://arxiv.org/html/2403.10131v2)

### Inferences
- Pleias-RAG is the template for Agathe:
  - From-scratch base on open data.
  - Large synthetic RAG mid-training set written by an open teacher (Gemma 3); a text-only teacher
    like Sabiá is sufficient for this role.
  - Literal-quote `<ref>` citations, and ~5% refusal examples.
- Agathe at 100M is **3.5x smaller than Pleias-350M**, whose base saw ~2T tokens. No precedent shows
  an abstractive 100M model reliably citing. Two pieces of evidence point the same way:
  - The ENIAC "≤3B paraphrase rather than cite" result.
  - The product rule ("answers are cited excerpts, never generated opinions").
- So Agathe should be **extractive by construction**. Its generation role shrinks to:
  - choosing among retrieved excerpts, or emitting span pointers (doc id + start/end) /
    copy-constrained quotes;
  - writing a templated connective sentence;
  - deferring.

  In other words it acts as a reader/selector on top of the retrieval stack, not a free generator.
- For Planalto statutes, the ENIAC data supports keeping BM25 prominent (with NFD normalization)
  and chunking at article level. That is consistent with the existing hybrid stack.

### Gaps
- Pleias-RAG's exact HotpotQA/2Wiki/MuSiQue scores are only in figures. No citation-precision
  figure is published.
- No numbers were found for SmolLM2, MiniCPM or Phi on RAG-with-citations at ≤1B.

---

## Q6. Copy/pointer mechanisms and constrained decoding to force faithful quoting; faithfulness metrics

### Takeaway
Faithful quoting can be *guaranteed* rather than learned: restrict decoding inside a quote span to
token sequences that occur in the retrieved passages (a trie/automaton over the passages), or
predict span pointers. Then verify with exact-match plus NLI-based citation precision/recall.

### Cited Findings
- **Pointer-generator networks (See et al., ACL 2017, older):** a soft switch between generating
  from the vocabulary and copying from the source via attention. It reduced factual errors in
  summarization. **[abstract, recalled]** — [arXiv 1704.04368](https://arxiv.org/abs/1704.04368)
- **CopyNet (Gu et al., ACL 2016, older):** a copy mechanism for seq2seq. **[recalled]** — [arXiv 1603.06393](https://arxiv.org/abs/1603.06393)
- **"Copy is All You Need" (Lan et al., ICLR 2023):** generation as copying phrases from an
  existing text collection. **[recalled]** — [arXiv 2307.06962](https://arxiv.org/abs/2307.06962)
- **Prefix-trie constrained beam search (GENRE, De Cao et al., ICLR 2021, older):** constrains
  autoregressive output to a closed set of valid strings, applied to entity names. The same idea
  applies to quotes from retrieved passages. **[recalled]** — [arXiv 2010.00904](https://arxiv.org/abs/2010.00904)
- **Faithfulness metrics:**
  - RAGAS faithfulness = fraction of answer claims supported by the context (the metric ENIAC
    used). — [ENIAC PDF](https://sol.sbc.org.br/index.php/eniac/article/download/46934/46691/); [RAGAS arXiv 2309.15217](https://arxiv.org/abs/2309.15217)
  - ALCE citation recall/precision via NLI. — [arXiv 2305.14627](https://arxiv.org/abs/2305.14627)
  - Character-level span precision/recall (LegalBench-RAG; see Q7).
  - ENIAC warns that oracle-referenced BERTScore can invert faithfulness rankings. — [ENIAC PDF](https://sol.sbc.org.br/index.php/eniac/article/download/46934/46691/)

### Inferences
- For Agathe the cheapest faithful design:
  - The model emits `<quote doc=ID>` and then decoding is masked to continuations of substrings of
    passage ID, using a suffix automaton or trie over the tokenized passage. This runs CPU-friendly
    in pure Python.
  - Alternatively, output (doc_id, start, end) pointers and render the verbatim text from the
    source. This gives byte-exact quotes and `origin_ref` for free.
- Pair this with an exact-substring check at serve time; the repo already serves chat runs "only as
  quoted passages". Measure quote exact-match rate, citation precision/recall, and deferral
  correctness.

### Gaps
- No paper was found that quantifies constrained-quote decoding specifically for ≤150M models.

---

## Q7. Legal-domain RAG evidence (LegalBench-RAG, Stanford "Hallucination-Free?", Brazilian datasets)

### Takeaway
Even commercial legal RAG tools hallucinate 17–33% of the time. Retrieval quality is the
bottleneck: character-level recall is ~35% for naive chunking on LegalBench-RAG. Brazilian legal
retrieval and RAG benchmarks now exist (JUÁ/Ulysses, BR-TaxQA-R, JurisTCU) and show BM25 strong on
legislation.

### Cited Findings
- **Stanford RegLab/HAI "Hallucination-Free?" (Magesh et al., JELS 2025; preprint May 2024):**
  - Lexis+ AI and Ask Practical Law AI hallucinated on more than 17% of queries; Westlaw
    AI-Assisted Research on more than 33–34% (figures differ slightly between versions).
  - Lexis+ AI was accurate on 65% of queries, Westlaw on 42%.
  - Hallucination includes a false assertion that a cited source supports a claim.
  - Vendors' "RAG prevents hallucination" claims were unsupported. — [arXiv 2405.20362](https://arxiv.org/html/2405.20362v1); [Stanford HAI](https://hai.stanford.edu/news/ai-trial-legal-models-hallucinate-1-out-6-queries); [JELS PDF](https://nlp.stanford.edu/~manning/papers/Magesh-Hallucination%E2%80%90Free-2025.pdf)
- **LegalBench-RAG (2024):**
  - 6,858 query–answer pairs over a corpus of more than 79M characters, built by tracing LegalBench
    queries back to source spans.
  - Metrics: character-level precision and recall of retrieved snippets.
  - A third-party replication reports Char-Recall@8 = 34.51% for naive 500-char chunks with
    text-embedding-3-large. Structure-aware chunking plus hybrid retrieval reached 70.65% vs 47.25%
    for naive hybrid. Precision was ~1–5% at k=1.
  - Source: [arXiv 2408.10343](https://arxiv.org/abs/2408.10343); [StrucChunk arXiv 2610.26313](https://arxiv.org/pdf/2610.26313)
- **Brazilian resources:**
  - BR-TaxQA-R: 715 income-tax questions from the Receita Federal 2024 Q&A, released on HF. — [arXiv 2505.15916](https://arxiv.org/html/2505.15916v1)
  - JurisTCU: 16,045 documents, 150 judged queries. — [arXiv 2503.08379](https://arxiv.org/pdf/2503.08379)
  - JUÁ: a Brazilian legal IR leaderboard including Ulysses-RFCorpus (legislative). — [arXiv 2604.06098](https://arxiv.org/html/2604.06098)
  - IJCAI 2026 civil-procedure RAG evaluation: 3,012 synthetic instances, 7 query types, expert
    validated. It argues semantic similarity ≠ legal correctness. — [IJCAI 2026](https://www.ijcai.org/proceedings/2026/0659.pdf)
  - CADE M&A QA benchmark. — [JBCS 2026](https://journals-sol.sbc.org.br/index.php/jbcs/article/download/5703/3863/37637)
  - Small-model Portuguese legal RAG faithfulness numbers: see Q5. — [ENIAC PDF](https://sol.sbc.org.br/index.php/eniac/article/download/46934/46691/)

### Inferences
- The Stanford result supports the product rule. A "false claim that a source supports X" is
  exactly what verbatim-excerpt answers with exact-substring verification eliminate. The residual
  risk moves to *retrieval and selection* errors (wrong article), which is where the three-way
  decision and deferral belong.
- Ulysses-RFCorpus (legislative, from the Chamber of Deputies) is the closest public eval for a
  Planalto-statute RAG and could serve as an external sanity benchmark for retrieval. Domain
  overlap with Maria da Penha / family law is unverified.

### Gaps
- No Brazilian benchmark was found specific to family law / Lei Maria da Penha statutes, or to
  TJDFT.
- The original LegalBench-RAG paper's own precision/recall tables were not retrieved.
