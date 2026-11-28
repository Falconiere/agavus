# Post-training for small LMs (100M–1B) and the pretrain/post-train framework ecosystem

Context: Agathe is a ~100M Qwen-style model trained from scratch in own PyTorch code
(`src/agavus/model/agathe.py`: RoPE with rotate-half, RMSNorm, SwiGLU, GQA 8q/2kv heads,
tied embeddings, **no biases anywhere**, raw `Tensor` weights used as `x @ W`). SFT'd on ~85k
short dialogues; fluent but factually wrong. Product rule: answers are cited excerpts.

Source-quality legend: items marked **[fetched]** were read from the primary source in this
session (2026-11-28). Items marked **[recalled]** come from the cited primary paper/card as I know
it, but were not re-fetched this session; the report writer should treat their exact numbers as
needing a spot check. "Older" = result from 2023–early 2025.

---

## 1. SFT data for small models: recipes, quantity vs quality, what small models can absorb

### Takeaway
Every sub-1B instruct model with a public recipe uses the same two-step shape: SFT on a large
(hundreds of thousands of rows) synthetic/distilled chat set, then DPO on UltraFeedback-style pairs.
SmolLM2's explicit lesson is that small models need a *trimmed, simpler* SFT mix (shorter turns,
no hard tasks). SFT teaches format and how to use knowledge the model already has. It does not
reliably add facts (see §4), which explains why Agathe is fluent but wrong.

### Cited Findings
- **SmolLM2 SFT (1.7B):** SmolTalk mixes new synthetic sets, generated with distilabel, with
  existing sets: MagPie-Ultra (~1M 3-turn conversations from Llama-3.1-405B-Instruct-FP8, filtered
  with smaller Llama models, ArmoRM and gte-large), Smol-Constraint (36k, decontaminated against
  IFEval), Smol-Summarization (~1M), Smol-Rewrite (~600k), 50k Python, 30k SystemChats2.0, 80k
  APIGen function calling, 3.7k LongAlign, 100k OpenHermes2.5, plus NuminaMath-CoT and MetaMathQA
  (math was 20% of the mix in ablations). SFT settings: **2 epochs, global batch 128, seq 8192,
  lr 3e-4** [fetched] — [SmolLM2 paper, arXiv 2502.02737](https://arxiv.org/html/2502.02737)
- **SmolLM2 DPO:** UltraFeedback was "most consistent" among the sets tried (UltraInteract,
  Capybara and ORCA were also tested). Settings: **2 epochs, lr 1e-6, beta 0.5, batch 128,
  seq 1024** [fetched] — [SmolLM2 paper](https://arxiv.org/html/2502.02737)
- **Small-model variant (135M/360M):** SFT used a filtered SmolTalk (**smol-smoltalk**) with
  complex tasks such as function calling and the hard MagPie-Ultra examples removed "to suit the
  models' capacity", then DPO on UltraFeedback. These models were pretrained on 2T tokens (135M)
  and 4T tokens (360M) with WSD (20% decay) and lr 3e-3 [fetched] —
  [SmolLM2 paper](https://arxiv.org/html/2502.02737)
- **smol-smoltalk card:** ~485k rows (460k train / 24.2k test). Compared with SmolTalk it has
  shorter conversations, less task-specific data, no function calling, fewer rewrite and summarize
  examples, and no advanced math. It is "adapted for models with fewer than 1B parameters" because
  "smaller models have limited capacity" [fetched] —
  [HF dataset card](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk)
- SmolLM2-1.7B-Instruct scores IFEval 56.7 (Qwen2.5-1.5B-Instruct 47.4), MT-Bench 6.13 (Qwen
  6.52), GSM8K 48.8 (Qwen 63.3). The paper reports instruct scores **only for 1.7B**; 135M/360M
  scores are on the model cards [fetched] — [SmolLM2 paper](https://arxiv.org/html/2502.02737)
- **Tucano (Portuguese, from scratch, 160M–2.4B; closest analogue to Agathe):** SFT on >600k
  pairs (GPT4-500k-PTBR 565,536 + Orca-Math-PT 64,073 + Instruct-Aira v3 50,000), then DPO on 35k
  preference triplets. **Only the 1b1 and 2b4 models were aligned; the 160m and 630m were not.**
  AlpacaEval-PT length-controlled win rate: 2b4-Instruct 13.00%, 1b1-Instruct 8.80% (Sabiá-7b and
  Gervásio-7b <0.1%). Stack: plain PyTorch + HF Tokenizers/Datasets + TRL for DPO, DDP,
  FlashAttention 2, Liger kernels. Pretraining corpus GigaVerbo: 145M documents, 780 GB, ~200B
  tokens, ~70% kept by a learned quality filter [fetched] —
  [Tucano, arXiv 2411.07854](https://arxiv.org/html/2411.07854)
- **Pleias-RAG-350M (closest product analogue: a small model that cites sources):** a fine-tune
  of Pleias-350m-Preview, which is itself pretrained from scratch on open Common Corpus data. It
  was trained on a large synthetic dataset emulating multilingual retrieval, with **native citation
  and literal-quote grounding** (Wikipedia-style citation syntax, "(…)" for shortened excerpts),
  query routing, reformulation, reranking, and a reasoning trace that can end in refusal. Its
  Portuguese is weaker than its French, German, Italian and Spanish. It is evaluated on HotpotQA,
  2Wiki and MuSiQue, where it is claimed to beat most models ≤4B. On translated HotpotQA, other
  sub-1B models dropped 10% to 30–35%, while Pleias showed "negligible" loss. Apache-2.0. The card
  does not state the synthetic dataset size [fetched] —
  [Pleias-RAG-350M card](https://huggingface.co/PleIAs/Pleias-RAG-350M)
- **TinyLlama-1.1B-Chat-v1.0** followed the Zephyr recipe: SFT on a UltraChat variant, then DPO
  on UltraFeedback (older, 2024) [recalled] —
  [model card](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0)
- **Zephyr-7B** ("distilled DPO"): distilled SFT on UltraChat, then DPO on UltraFeedback where
  GPT-4 ranks the responses (AI feedback, no human labels). MT-Bench 7.34 (older, 2023)
  [recalled] — [Zephyr, arXiv 2310.16944](https://arxiv.org/abs/2310.16944)
- **Qwen2.5-0.5B-Instruct:** the Qwen2.5 report describes >1M SFT samples followed by two-stage
  RL (offline DPO, then online GRPO with a reward model), applied across sizes including 0.5B. The
  0.5B is also distilled from far larger pretraining (18T tokens) (older, Dec 2024) [recalled] —
  [Qwen2.5 tech report, arXiv 2412.15115](https://arxiv.org/abs/2412.15115)
- **LIMA "less is more":** 1,000 curated examples fine-tuned LLaMA-65B to responses judged
  equivalent to or better than GPT-4 in 43% of cases. The thesis is "superficial alignment": the
  knowledge comes from pretraining and SFT teaches format/style. The result is at **65B**, not
  small scale (older, 2023) [recalled] — [LIMA, arXiv 2305.11206](https://arxiv.org/abs/2305.11206)
- **MobileLLM (125M/350M):** the paper is about sub-billion architecture (deep-and-thin, embedding
  sharing, GQA, block-wise weight sharing) and reports chat and API-calling results after
  fine-tuning. I did not verify its SFT data recipe this session [recalled] —
  [MobileLLM, arXiv 2402.14905](https://arxiv.org/abs/2402.14905)

### Inferences
- For a 100M model, the SmolLM2 and Tucano evidence points the same way: keep SFT turns short,
  single-skill and in-distribution. Tucano's team chose not to align 160M/630M at all. Agathe is
  below the smallest public *aligned* from-scratch Portuguese model (Tucano-1b1). Chat quality
  ceilings measured at 1B+ should not be expected.
- With 85k dialogues already, more SFT rows will not fix factual errors. What matters is which
  facts the answers rely on (§4). The Pleias-RAG design (the model copies and cites retrieved text
  rather than recalling facts) is the post-training pattern that matches the product rule: the
  model only has to learn a *copy-with-citation* skill, which small models can absorb, rather than
  the law itself.
- SmolLM2 used 2 SFT epochs. Gekhman et al. (§4) find that the best point is early-stopping
  before Unknown examples are fitted. Multi-epoch SFT is fine when the targets are copyable from
  the context, and harmful when targets are facts the model does not know.

### Gaps
- Exact SFT data recipes for MobileLLM chat variants, and the 135M/360M Instruct benchmark numbers
  (they are on the model cards, which I did not fetch).
- I found no controlled study of SFT data *quantity* specifically at ~100M parameters. LIMA is
  65B, and SmolLM2's choice to trim the mix is stated, not quantified.

---

## 2. Preference optimization (DPO, ORPO, SimPO, KTO) at <1B, and building pairs

### Takeaway
DPO on UltraFeedback-style pairs is the default final step even at 135M (SmolLM2) and 1.1B
(TinyLlama, Tucano). ORPO and SimPO remove the reference model, which saves memory, but the
headline results are at 2.7B–9B. At 100M on a 4090, memory is not the constraint, so DPO with a
frozen reference copy is affordable. The useful lever is **how the pairs are built**: verifiable,
citation-based pairs fit this product better than judge-scored style pairs.

### Cited Findings
- SmolLM2 135M/360M/1.7B all used **DPO on UltraFeedback** after SFT. For 1.7B: lr 1e-6, beta
  0.5, 2 epochs [fetched] — [SmolLM2](https://arxiv.org/html/2502.02737);
  [smol-smoltalk card](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk)
- Tucano-1b1/2b4 used **DPO on 35k Portuguese preference triplets via TRL** [fetched] —
  [Tucano](https://arxiv.org/html/2411.07854)
- **ORPO:** monolithic, *reference-model-free* odds-ratio preference loss added to SFT, so there
  is no separate alignment phase. Phi-2 (2.7B), Llama-2 (7B) and Mistral (7B) trained on
  UltraFeedback alone reach AlpacaEval 2.0 up to 12.20%, IFEval 66.19% (instruction-level loose)
  and MT-Bench 7.32. The abstract says the odds ratio was studied "across diverse sizes from 125M
  to 7B", but the abstract has no small-model numbers [fetched] —
  [ORPO, arXiv 2403.07691](https://arxiv.org/abs/2403.07691)
- **SimPO:** reference-free; uses the length-normalized average log-prob as the implicit reward
  plus a target margin. It is reported to beat DPO by up to 6.4 points on AlpacaEval 2 and 7.5 on
  Arena-Hard, at 7B–9B scale [recalled] —
  [SimPO, arXiv 2405.14734](https://arxiv.org/abs/2405.14734)
- **KTO:** needs only binary desirable/undesirable labels per output (no pairs). It matches or
  beats DPO "from 1B to 30B" [recalled] — [KTO, arXiv 2402.01306](https://arxiv.org/abs/2402.01306)
- **Pairs from AI feedback (RLAIF / UltraFeedback-style):** Zephyr's dDPO uses GPT-4 ratings of
  4 completions per prompt, takes the best as chosen and a random lower one as rejected (older,
  2023) [recalled] — [Zephyr](https://arxiv.org/abs/2310.16944)
- **Pairs from a factuality check:** FactTune builds factuality preference rankings automatically,
  either reference-based (FactScore-style claim checking against retrieval/Wikipedia) or
  reference-free (model confidence), then trains with DPO. At 7B it cut factual error rate by 58%
  (biographies) and 40% (medical QA) relative to Llama-2-chat (older, 2023) [fetched] —
  [FactTune, arXiv 2311.08401](https://arxiv.org/abs/2311.08401)

### Inferences
- **Verifiable pair construction for Agathe** (an inference from FactTune plus the product rule):
  sample N answers per (question, retrieved articles). Score each with deterministic checks:
  (a) every quoted span is a verbatim substring of the retrieved text; (b) the cited article id is
  the one containing the span; (c) the gold article is cited, where a gold label exists;
  (d) abstention when retrieval holds no support. Chosen = passes all checks, rejected = fails
  (b) or (a). Use the Maritaca S5 judge only as a tie-breaker for relevance. The pairs are then
  grounded in string checks, not in judge opinion, which also fits AGENTS.md "cited excerpts,
  never generated opinions".
- KTO suits this setup because the checks naturally give per-sample pass/fail labels without
  needing a matched pair.
- At 100M, the reference model for DPO costs ~100M params of extra memory, which is negligible
  on a 24 GB 4090. ORPO's advantage is mostly that it is a single stage, not memory.
- Preference tuning cannot add the law to the weights. It can only push probability mass toward
  copying and citing correctly, and toward abstaining.

### Gaps
- I found no published DPO/ORPO/SimPO ablation at ~100M showing the size of the gain. SmolLM2
  does not report a pre-/post-DPO delta for 135M in the paper.
- ORPO's small-scale (125M–1.3B) numbers are in the full paper, which I did not read.

---

## 3. RL with verifiable rewards (GRPO) at tiny scale, and fit for a citation reward

### Takeaway
GRPO-style RLVR works from ~0.5B upward *when the base model already sometimes produces the
right answer*. It amplifies existing ability rather than creating it. TinyZero reports that
Qwen2.5-0.5B *fails* to learn its reasoning task, while SimpleRL-Zoo gets 0.5B from 12.1 to 20.9
average on math with an easier data mix. For Agathe (100M, 5× smaller than the smallest positive
result), RL on "quote only retrieved text and cite the right article" is plausible only after SFT
makes the correct behavior appear in samples at a non-trivial rate. The reward is cheap and
exactly verifiable, which is the condition RLVR needs.

### Cited Findings
- **Yue et al. 2025** ("Does RL really incentivize reasoning capacity beyond the base model?"):
  RLVR beats the base model at small k, but the base model catches up and surpasses it at large k.
  - 32B on Minerva: base beats RL by ~9% at k=128.
  - GRPO on Qwen2.5-7B (Omni-MATH): pass@1 goes 26.1 → 42.5 while pass@256 goes 66.3 → 64.3.
  - AIME24 at k=1024: 13.3% of problems are solved only by the base model, 0% only by RL.
  - RL outputs have low perplexity under the base model, i.e. they lie within its prior.
  - Distillation (R1-Distill-Qwen-7B) *does* move pass@k above the base model.
  - Across PPO, GRPO, RLOO, Reinforce++, ReMax and DAPO, the gap between RL pass@1 and base
    pass@256 stays >40 points.
  - Tested at 7B–32B (Qwen2.5, LLaMA-3.1-8B), not <1B [fetched].
  — [arXiv 2504.13837](https://arxiv.org/html/2504.13837)
- **SimpleRL-Zoo** (zero-RL from base models, correctness-only reward):
  - Qwen2.5-0.5B: average 12.1 → 20.9 (GSM8K 36.7 → 49.5, MATH500 15.8 → 34.4).
  - Qwen2.5-1.5B: average 18.5 → 36.1 (MATH500 29.6 → 59.0).
  - Generalization for 0.5B: IFEval 9.6 → 14.4, MMLU 24.9 → 34.6.
  - **Data difficulty must match the model**: 0.5B trained on the Medium split. Mistral-7B on
    Hard data rarely earned reward, so length grew without accuracy and training collapsed.
  - **Strict format rewards hurt weaker models** (Llama-3.1-8B collapsed); the default reward is
    correctness only (+1/0).
  - Reasoning behaviors (subgoal setting, verification) grew 4–5× in Qwen 0.5B/1.5B [fetched].
  — [arXiv 2503.18892](https://arxiv.org/html/2503.18892)
- **TinyZero** (R1-Zero reproduction on Countdown, built on veRL, "< $30"): the README says "For
  Qwen2.5-0.5B base, we know it fails to learn reasoning". 3B works. The single-GPU config "works
  for model <= 1.5B". The repo is deprecated in favor of veRL [fetched] —
  [TinyZero README](https://github.com/Jiayi-Pan/TinyZero)
- **Open-RS** ("RL for reasoning in small LLMs: what works and what doesn't"): GRPO on
  DeepSeek-R1-Distill-Qwen-1.5B with ~7,000 samples, 4×A40 for 24 h, ~$42. AIME24 reaches 46.7%
  (o1-preview 44.6%). The authors report optimization instability and length-limit problems with
  longer training [fetched via search snippets] —
  [arXiv 2503.16219](https://arxiv.org/html/2503.16219v2)
- **1-shot RLVR:** a *single* training example takes Qwen2.5-Math-1.5B MATH500 from 36.0% to 73.6%
  (6-benchmark average 17.6 → 35.7), matching a 1.2k-example set. The authors stress that the gain
  includes format correction (the gain beyond format is +8.6 on MATH500). Exploration (an entropy
  loss) is critical. Test accuracy keeps improving after training accuracy saturates ("post-
  saturation generalization"). Results hold for GRPO and PPO [fetched] —
  [arXiv 2504.20571](https://arxiv.org/abs/2504.20571)
- **"There may not be an aha moment in R1-Zero-like training"** (Sea AI Lab / oat-zero): reports
  that self-reflection already appears in base models at epoch 0, and that superficial
  self-reflection is not necessarily effective (2025) [recalled] —
  [oat-zero blog](https://oatllm.notion.site/oat-zero)
- **GRPO origin:** DeepSeekMath introduced GRPO (PPO without a critic; the advantage is the reward
  normalized within a group of samples per prompt). DeepSeek-R1 used it at scale (older, 2024–25)
  [recalled] — [DeepSeekMath, arXiv 2402.03300](https://arxiv.org/abs/2402.03300);
  [DeepSeek-R1, arXiv 2501.12948](https://arxiv.org/abs/2501.12948)
- **TRL GRPOTrainer:**
  - Accepts a model id, a `PreTrainedModel` ("only causal language models") or a `PeftModel`.
  - Reward functions are plain Python receiving `prompts`, `completions`, `completion_ids` and
    every dataset column as kwargs, returning a list of floats; returning `None` excludes a
    sample; multiple functions are summed.
  - Defaults: `num_generations=8`, `beta=0.0` (no KL, so no reference model is loaded),
    loss_type default `"dapo"`, with alternatives `"dr_grpo"`, `"sapo"` and others.
  - vLLM is optional (colocate mode shares the GPU). Transformers continuous batching is
    "well-suited for single-GPU training" [fetched].
  — [TRL GRPO docs](https://huggingface.co/docs/trl/main/en/grpo_trainer)

### Inferences
- The proposed reward ("answer quotes only text present in the retrieved articles and cites the
  right article") is verifiable by string matching. That is the ideal RLVR setting, and stronger
  than a learned reward model. A reward sketch:
  - +1 if all quoted spans are exact substrings of the retrieved passages AND the cited id matches
    the passage holding each span;
  - partial credit for the right article;
  - +1 for abstention when no passage supports an answer (requires labeled "unsupported" prompts);
  - 0 otherwise.
  SimpleRL-Zoo's evidence argues against harsh format penalties at small scale.
- Yue et al. imply RL will **not** teach Agathe legal facts. It can sharpen copy-and-cite
  behavior the model already sometimes produces. Measure pass@k on the citation reward after SFT:
  if pass@16 ≈ 0, RL has no signal (the TinyZero 0.5B failure mode), so fix SFT first.
- This task is easier for a small model than math RL: the answer is in the context, so the policy
  needs copying and pointing (an attention/induction skill), not reasoning. That makes 100M more
  plausible here than on Countdown. This is an inference, not an observed result.
- Distillation beats RL at adding new ability (Yue et al.). For Agathe, teacher-written
  cite-and-quote demonstrations from S5 (verified by the same string checks before use) are the
  higher-leverage first step. GRPO comes second.

### Gaps
- I found no published RLVR result below 0.5B parameters. TinyZero's 0.5B is a negative result;
  SimpleRL-Zoo's 0.5B is positive with matched data difficulty.
- No paper found applying GRPO to citation/attribution rewards at <1B (attribution RL exists at
  7B+, e.g. for RAG citation, but I did not verify specific papers this session).

---

## 4. Hallucination reduction via post-training (new knowledge, refusal, factuality tuning)

### Takeaway
The strongest finding for Agathe's situation: **fine-tuning on facts the model does not already
know is learned slowly and linearly increases hallucination**. Training on examples the model
"maybe knows" is best. Relabeling unknowns as "I don't know", or refusal-aware tuning (R-Tuning),
keeps accuracy on the questions the model does answer. The SFT dialogues likely teach Agathe to
state legal facts it cannot know from a 100M from-scratch pretrain, which is exactly the
hallucination-inducing regime.

### Cited Findings
- **Gekhman et al. 2024** (PaLM 2-S, closed-book QA on EntityQuestions):
  - **SliCK categories:** HighlyKnown (greedy always correct), MaybeKnown (greedy sometimes
    correct), WeaklyKnown (greedy never correct, sampling sometimes), Unknown (never correct).
    The dataset split was ~24% / 23% / 17% / 36%.
  - Unknown examples are learned significantly slower and, once learned, *linearly* increase
    hallucination: a linear fit gives coefficient ≈ −8.3 for fitted Unknown and +7.3 for fitted
    Known (R² 0.86 in-distribution, 0.95 out-of-distribution).
  - **Early stopping** (typically 5–10 epochs) is best. In a 50/50 setup, accuracy fell from 43.0
    at early stop to 38.8 at convergence.
  - **Filtering out Unknown** leaves early-stop accuracy nearly unchanged and greatly reduces the
    overfitting.
  - **MaybeKnown-only training is best**: 43.6, vs 40.5 HighlyKnown-only and 37.5 Unknown-only.
  - **Relabeling Unknown as "I don't know"**: accuracy on answered questions stays at 61.8 at both
    early stop and convergence; the share answered moves 58.7% → 55.6% [fetched].
  — [arXiv 2405.05904](https://arxiv.org/html/2405.05904)
- **R-Tuning:** identifies the gap between parametric knowledge and the instruction data. Builds
  refusal-aware data: questions the model gets wrong get an uncertainty expression appended.
  Improves accuracy on known questions and refusal on unknown ones. Refusal generalizes
  out-of-domain as a "meta-skill" and improves calibration (older, 2023) [fetched, abstract only]
  — [R-Tuning, arXiv 2311.09677](https://arxiv.org/abs/2311.09677)
- **FactTune:** DPO on automatically ranked factuality pairs (retrieval-checked or
  confidence-based) gives 58% and 40% factual-error reductions at 7B (older, 2023) [fetched] —
  [arXiv 2311.08401](https://arxiv.org/abs/2311.08401)

### Inferences
- **Directly actionable:** audit the 85k dialogues for answers whose content is not recoverable
  from the prompt's context. For a 100M model nearly every legal fact is "Unknown" in SliCK terms.
  The safe form of an SFT target is *copied from the provided article text* plus a citation, or an
  explicit "não encontrei base no texto recuperado" (defer). This converts Unknown-fact targets
  into context-copy targets, which do not train the model to invent facts.
- Use the SliCK procedure on Agathe itself: sample answers for each training question *with and
  without* retrieved context. Drop or relabel to abstention the items where the context-free model
  is never right and the context does not contain the answer.
- Early stopping on a held-out *citation-correctness* metric, rather than training loss, follows
  directly from Gekhman's convergence result.
- An abstention target aligns with the repo's three-way decision ("When uncertain, defer").

### Gaps
- All of these results are at 3B–7B or PaLM 2-S. I found no replication at ~100M.
- I did not verify more recent (2025–26) abstention/"learning to refuse" papers at small scale.

---

## 5. Frameworks: what fits a custom single-GPU PyTorch codebase

### Takeaway
For a ~100M model on one 4090, no distributed framework is needed. Agathe's architecture (RoPE
rotate-half, RMSNorm, SwiGLU, GQA, tied embeddings, no biases) maps **exactly onto HF
`LlamaForCausalLM`**, not Qwen2 (Qwen2 has q/k/v biases). Writing a one-time weight exporter to
a Llama config is the cheapest way to unlock TRL (DPO/KTO/ORPO/GRPO), lm-eval-harness and vLLM,
while keeping pretraining and SFT in the own code. Minimal stack: own PyTorch (pretrain + SFT) +
an HF Llama exporter + TRL (preference/GRPO) + distilabel or a plain script against the S5 API
(synthetic data) + lm-evaluation-harness (evals). Optionally datatrove for corpus dedup/filtering.

### Cited Findings (license and activity verified via the GitHub API on 2026-11-28 [fetched]; descriptions are [recalled] from the READMEs)
- **TRL** (Apache-2.0, ~19.9k stars, active): SFT/DPO/ORPO/KTO/GRPO/RLOO trainers on top of
  `transformers.Trainer`. GRPO accepts a model id or a `PreTrainedModel` (causal LM only), custom
  Python rewards, optional colocated vLLM, `beta=0` by default (no ref model) [fetched docs] —
  [repo](https://github.com/huggingface/trl), [GRPO docs](https://huggingface.co/docs/trl/main/en/grpo_trainer)
- **nanotron** (Apache-2.0, ~2.9k stars, active): HF's 3D-parallel pretraining library, used for
  SmolLM. It has its own model definitions and is aimed at multi-GPU clusters; overkill for 1 GPU
  [recalled] — [repo](https://github.com/huggingface/nanotron)
- **torchtitan** (BSD-3-Clause, ~6.0k stars, very active): PyTorch-native pretraining with FSDP2,
  TP/PP, `torch.compile`, Float8. Ships its own Llama-family model code. A custom `nn.Module` can be
  registered, but the value is in multi-GPU scaling [recalled] —
  [repo](https://github.com/pytorch/torchtitan)
- **litgpt** (Apache-2.0, ~13.8k stars, active): hackable single-file model implementations, plus
  pretrain/finetune/LoRA/eval recipes, and single-GPU friendly. It uses its own `GPT` class with
  configs that cover Llama/Qwen-style. Converters to and from HF exist. Adopting it means mapping
  Agathe weights into litgpt's config [recalled] — [repo](https://github.com/Lightning-AI/litgpt)
- **llm-foundry / Composer** (Apache-2.0): the repo is **archived (read-only)**, last push
  2026-03-25. Do not adopt [fetched] — [repo](https://github.com/mosaicml/llm-foundry)
- **Megatron-LM** (NVIDIA's custom BSD-style license; the GitHub API reports `NOASSERTION`): the
  reference for multi-node tensor/pipeline parallel training, with heavy dependencies (Apex,
  Transformer Engine). Not suited to a 100M single-GPU custom model [fetched license; recalled
  description] — [repo](https://github.com/NVIDIA/Megatron-LM)
- **GPT-NeoX** (Apache-2.0, active): EleutherAI's Megatron+DeepSpeed-based trainer (Pythia). It is
  config-driven with its own model code, and multi-GPU oriented [recalled] —
  [repo](https://github.com/EleutherAI/gpt-neox)
- **nanoGPT** (MIT, last push 2025-11) / **modded-nanogpt** (MIT, active) / **nanochat** (MIT,
  ~61k stars): minimal single-file PyTorch GPT training. modded-nanogpt is the speedrun lineage
  (Muon optimizer, architecture tweaks), a source of *ideas* to port into own code. nanochat
  (Karpathy) is an end-to-end tokenizer → pretrain → midtrain → SFT → RL small-chat pipeline in
  plain PyTorch, and the closest stylistic match to Agathe's own codebase [fetched metadata;
  recalled description] — [nanoGPT](https://github.com/karpathy/nanoGPT),
  [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt),
  [nanochat](https://github.com/karpathy/nanochat)
- **OLMo-core** (Apache-2.0, active): AI2's modular training library for OLMo 2/3, built on
  FSDP/torch. It is fully open, but research-cluster oriented [recalled] —
  [repo](https://github.com/allenai/OLMo-core)
- **datatrove** (Apache-2.0, active): HF's data-processing pipelines (readers, filters, MinHash
  dedup, language ID, tokenization), used for FineWeb. CPU-friendly, so it fits corpus cleaning
  [recalled] — [repo](https://github.com/huggingface/datatrove)
- **distilabel** (Apache-2.0, active): synthetic data and AI-feedback pipelines (generation, LLM
  judges, UltraFeedback-style rating). SmolTalk was built with it. Works with OpenAI-compatible
  endpoints, so it could plausibly point at the Maritaca API [fetched for SmolTalk usage; recalled
  otherwise] — [repo](https://github.com/argilla-io/distilabel);
  [SmolLM2](https://arxiv.org/html/2502.02737)
- **axolotl** (Apache-2.0, active): YAML-config fine-tuning wrapper over HF/TRL. It requires HF
  models [recalled] — [repo](https://github.com/axolotl-ai-cloud/axolotl)
- **Unsloth** (Apache-2.0, ~80k stars, active): fast, low-memory LoRA/full fine-tune and GRPO for
  *supported HF architectures* (Llama/Qwen/Gemma…). Its gains matter at 1B+ on limited VRAM, not
  at 100M [recalled] — [repo](https://github.com/unslothai/unsloth)
- **OpenRLHF** (Apache-2.0, active): Ray + vLLM + DeepSpeed RLHF (PPO/GRPO/REINFORCE++/DPO). It is
  built for multi-GPU and HF models [recalled] — [repo](https://github.com/OpenRLHF/OpenRLHF)
- **verl** (Apache-2.0, ~24k stars; **moved from volcengine/verl to verl-project/verl**): HybridFlow
  RL (PPO/GRPO/DAPO…) with FSDP/Megatron + vLLM/SGLang. TinyZero was built on it (single GPU ok for
  ≤1.5B per TinyZero). HF models [fetched metadata] — [repo](https://github.com/verl-project/verl);
  [TinyZero](https://github.com/Jiayi-Pan/TinyZero)
- **Tucano precedent**: a from-scratch Portuguese family (160M–2.4B) trained with plain PyTorch +
  HF libs + TRL for DPO, with no big framework [fetched] —
  [Tucano](https://arxiv.org/html/2411.07854)

### Inferences
- **HF compatibility path** (inference from reading `src/agavus/model/agathe.py` plus HF Llama
  semantics):
  1. Map Agathe's config to `LlamaConfig` (hidden_size=width, intermediate_size=SwiGLU hidden,
     num_attention_heads, num_key_value_heads, num_hidden_layers, `tie_word_embeddings=True`,
     `attention_bias=False`, `mlp_bias=False`, rope_theta = Agathe's RoPE base, rms_norm_eps
     equal to Agathe's eps, max_position_embeddings=context).
  2. Transpose weights, because Agathe uses `x @ W` and HF `nn.Linear` stores `W.T`.
  3. Check that HF's rotate-half RoPE convention matches (Agathe's `rotate` is rotate-half, which
     is what HF Llama uses).
  4. Wrap the own `tokenizers` BPE in a `PreTrainedTokenizerFast` with a chat template.
  5. Verify logits equality on fixed inputs (a test with synthetic tokens fits the repo's testing
     rules).
  Agathe's sliding KV-cache truncation is inference-only and does not affect training equivalence
  within `context`. Qwen2 is the wrong target (it adds qkv bias); Qwen3 adds QK-norm.
- **Alternative without HF:** at 100M, DPO/KTO/GRPO are each ~100–200 lines on top of an existing
  SFT loop with answer-only masking: per-token log-probs of chosen/rejected under policy and a
  frozen reference copy, plus group-normalized advantages for GRPO. This keeps the "own code"
  ethos and mypy-strict typing. The repo memory already says "own LoRA (no peft)", which suggests
  the owner prefers own implementations. TRL is then useful as a *reference implementation* to
  diff against, not a dependency.
- Generation throughput is the GRPO bottleneck. At 100M, plain PyTorch sampling with a KV cache on
  a 4090 is likely sufficient for ~8 samples × short answers. vLLM is not required (and would need
  the HF export anyway).
- Keep in mind the repo invariant "Pure Python, CPU-only; the lab may use but never require a
  GPU". All the frameworks above are Python, but vLLM, Unsloth and Megatron effectively require
  CUDA, so they should stay lab-only optional extras.

### Gaps
- I did not verify, for each framework, whether a non-HF `nn.Module` is accepted without
  conversion. Statements about torchtitan/litgpt custom-model registration are recalled, not
  checked against current docs.
- No benchmark found for TRL GRPO throughput at 100M on a single 4090.

---

## 6. Evaluation: Portuguese and legal benchmarks for small models, LLM-as-judge

### Takeaway
Standard Portuguese multiple-choice exam benchmarks (ENEM, BLUEX, OAB) are **near-random and
uninformative for small models**: Tucano found them uncorrelated with training progress, and OAB
showed essentially no correlation. For a 100M model, use cloze/LM benchmarks (CALAME-PT,
LAMBADA-PT) to track pretraining, and a task-specific, verifiable eval for the product
(citation exact-match, article-id accuracy, abstention correctness). Use the teacher judge only
for residual answer quality. The Open PT LLM Leaderboard is now archived.

### Cited Findings
- **Tucano, on which benchmarks are informative:** only CALAME-PT, LAMBADA-PT, ARC-PT and
  HellaSwag-PT rose consistently with training tokens. ENEM, BLUEX and OAB showed weak or
  inconsistent correlation (OAB essentially uncorrelated). FaQuAD-NLI was uncorrelated. HateBR and
  ASSIN2-STS showed inverse scaling at 2b4. ASSIN2-RTE fluctuated sharply.

  | Benchmark | Tucano-160m | Tucano-630m |
  |---|---|---|
  | CALAME-PT | 52.31 | 56.55 |
  | LAMBADA-PT | 28.16 | 33.13 |
  | ARC-PT | 27.01 | 28.89 |
  | HellaSwag-PT | 33.07 | 39.41 |

  [fetched] — [Tucano](https://arxiv.org/html/2411.07854)
- **Open Portuguese LLM Leaderboard:** 9 tasks, with result keys `enem_challenge`, `bluex`,
  `oab_exams`, `assin2_rte`, `assin2_sts`, `faquad_nli`, `hatebr_offensive`,
  `portuguese_hate_speech` and `tweetsentbr`. The HF Space is now marked **archived** [fetched] —
  [results JSON](https://huggingface.co/spaces/eduagarcia/open_pt_llm_leaderboard/blob/183ec6154d450d56b5776ad190fb20a18d5eb909/proprietary_models_results.json);
  [Space](https://huggingface.co/spaces/eduagarcia/open_pt_llm_leaderboard)
- Exam coverage, per a leaderboard announcement (secondary source, LinkedIn): ENEM 2010–2023,
  BLUEX (USP/Unicamp) 2018–2024, OAB 2010–2018; only image-free questions are scored [fetched via
  search snippet; secondary] — [LinkedIn post](https://br.linkedin.com/in/vadd1)
- Tucano publishes lm-eval-harness-style result files for these tasks [fetched] —
  [Tucano-1b1 results-pt.json](https://huggingface.co/TucanoBR/Tucano-1b1/blob/main/results-pt.json)
- **CLARIN-PT-LDB** (2026): a newer leaderboard for European Portuguese covering language, culture
  and civility. It cites the Open PT leaderboard as precedent [fetched snippet] —
  [arXiv 2603.12872](https://arxiv.org/abs/2603.12872)
- **AlpacaEval-PT** (LLM-judge win rate) was used for Tucano-Instruct: 13.00% at 2b4, 8.80% at
  1b1 [fetched] — [Tucano](https://arxiv.org/html/2411.07854)

### Inferences
- OAB multiple-choice at 100M will be at chance (~25% with 4 options). It is useful only as a
  sanity floor, not as a progress metric.
- Product eval suggestion: a held-out, case-split set of (question, retrieved articles, gold
  article id, gold supporting span or "unsupported"). Score with deterministic metrics: quote
  exact-match rate, citation accuracy, abstention precision/recall, M→F misroute rate per the
  safety ceiling. These are the same checks as the RL/DPO reward, so train and eval stay aligned.
  Use a Maritaca S5 judge (pinned prompt, rubric, blind A/B) only for fluency and relevance, and
  report judge agreement on a small human-labeled subset.
- The repo already has `docs/evals.md` and `docs/response-quality.md`. New evals should extend
  those rather than adopt the archived leaderboard.

### Gaps
- Exact few-shot counts and the harness fork for the Open PT leaderboard were not confirmed (the
  Space is archived and its docs were not readable in this fetch).
- I found no small-model results on a Brazilian *legal* benchmark beyond OAB (e.g., no verified
  Maria da Penha / family-law QA benchmark). OAB numbers for <1B models were not found.
