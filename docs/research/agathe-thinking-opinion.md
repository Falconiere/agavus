# Agathe that thinks and still gives an opinion (research, 2026-12-04)

Scope: how to train Gemma 4 12B-it + LoRA (QLoRA SFT on one rented RTX 5090, about R$ 900 of GPU
left) to reason in Gemma 4's thinking channel before answering, while keeping the firm,
advocate-style opinion of v2.3 (takes the asker's side, applies the excerpts to the facts, cites
only what is shown, defers only when the excerpts do not cover the question, never presumes the
other party lies, never helps get around a protective order). Sources are 2024-2026 papers and
docs found through Exa and Context7 by two research agents, read at passage level unless marked
"abstract"; design choices were checked with Jev. Claims not verified are listed at the end.

## Answer in short

Teach a **short, structured thought in Portuguese**, not free reasoning: name the issue, give each
relevant excerpt a verdict (supports / partially supports / irrelevant) with the span that matters,
decide (answer / partial / defer), state the position Agathe takes for the asker, then write the
firm answer. Train it by **SFT on teacher-written traces for our own questions**, filtered by our
deterministic citation check, a decision check and an opinion/safety review, with **15-20%
deferral examples built as near misses** and the exam questions as an over-refusal canary. Measure
with the same blind benchmark (judges see only the final answer), plus refusal counts, firmness
and latency. Rejection sampling from the student comes next; GRPO only if that plateaus.

## A. Distilling reasoning into a small model

- Small curated sets work for larger students: s1 used 1,000 traces; LIMO 817
  ([s1](https://arxiv.org/abs/2501.19393), [LIMO](https://arxiv.org/abs/2502.03387)). Results with
  ~1k examples grow with student size (a 7B gets far less than a 32B; second-hand numbers).
- Generic reasoning distillation does **not** transfer to law: R1-distilled 7B/14B score below
  plain instruct models on legal benchmarks; ~16.5k in-domain legal traces (~720 thinking tokens)
  closed the gap and GRPO on 8k items added more ([EMNLP 2025](https://aclanthology.org/2025.emnlp-main.915.pdf)).
  So traces must be on our own questions and excerpts.
- Shorter is safer for small students: long-CoT students "fail to stop"; a mostly-short mix worked
  best up to 3B ([ACL Findings 2025](https://aclanthology.org/2025.findings-acl.1301.pdf)); keeping
  the shortest correct trace per question cut tokens ~30% at equal accuracy
  ([2502.20122](https://arxiv.org/html/2502.20122v3)). Repeating few examples over more epochs can
  beat more data ([2602.11149](https://arxiv.org/abs/2602.11149)).
- Unsloth's Gemma 4 guide advises mixing reasoning examples with direct answers, keeping at least
  75% reasoning ([docs](https://unsloth.ai/docs/models/gemma-4/train), undated).
- Risks: traces are often unfaithful to what drove the answer
  ([2505.05410](https://arxiv.org/html/2505.05410)); answer accuracy can rise while step errors rise
  ([2605.28301](https://arxiv.org/html/2605.28301), abstract); reasoning models overthink missing
  premises and fail to abstain ([2504.06514](https://arxiv.org/abs/2504.06514), abstract).
  Grade the answer and its citations, never the thought alone.

## Language of the thought

Translated English traces generally beat forcing a teacher to think in the target language
([ICLR 2026, 2508.14828](https://arxiv.org/abs/2508.14828); Portuguese not confirmed), and forcing
the thinking language costs accuracy ([2505.22888](https://arxiv.org/abs/2505.22888)). In
Portuguese, Bode Reasoning translated Gemini traces and kept OAB results flat or +3%
([PROPOR 2026](https://aclanthology.org/2026.propor-1.95.pdf)); Portuguese medical rationales made
students reason in pt-BR, more concisely ([2610.16713](https://arxiv.org/abs/2610.16713)).
Jev preferred translated traces (0.86). **Decision: write the ledger in Portuguese directly** —
it is short and structured, not free reasoning, and the owner reads it in the chat; run one
translated variant only if Portuguese traces lag.

## B. Thinking over retrieved excerpts, and the over-refusal problem

- The closest match to our problem: a thought that labels each document supports / partially
  supports / irrelevant with its key fact, then decides, raised refusal F1 from ≤0.43 to ≥0.83, and
  answer-only fine-tuning trailed trace supervision on every metric; the "partial" class exists
  because binary labels "cause refusal whenever no single snippet is individually decisive"
  ([From Evidence to Judgment, 2512.16795](https://arxiv.org/abs/2512.16795); 736 items, not legal).
  That is v2.5's failure mode.
- RAFT's chain of thought quotes the oracle document and helps on most datasets
  ([2403.10131](https://arxiv.org/abs/2403.10131)); Chain-of-Note's per-document notes gave +7.9 EM
  on noisy documents and +10.5 in rejecting unknowns ([2311.09210](https://arxiv.org/abs/2311.09210)).
- Counter-evidence: reasoning fine-tuning degraded abstention by 24% on average
  ([AbstentionBench](https://arxiv.org/abs/2506.09038)); the refuse/answer outcome is often fixed
  before the thought is written ([2606.25013](https://arxiv.org/abs/2606.25013)). Hence the decision
  must be trained explicitly and measured, not assumed.
- Share of deferral examples: 15% was the knee in one study
  ([Keskin 2026](https://doi.org/10.3390/app16136645)); 22% best and a sharp recall drop above 26%
  in another, where a two-stage curriculum (style first, refusal calibration second) cut IDK answers
  from 46.5% to 13.2% ([FinRAG-12B, 2605.05482](https://arxiv.org/abs/2605.05482)). Unanswerable
  cases should be near misses (similar but insufficient excerpts), and over-refusal is itself a
  failure (Trust-Align, ICLR 2025; cited by the research agent without a link).

## C. Keeping the opinion

- Chain of thought can weaken a persona through "attention diversion and linguistic style drift"
  ([ACL Findings 2025](https://doi.org/10.18653/v1/2025.findings-acl.537)); putting the role inside
  the reasoning preserved it, while long unguided reasoning hurt
  ([Thinking in Character, 2506.01748](https://arxiv.org/abs/2506.01748)).
- Reasoning can rationalize the user's claims (sycophancy) ([SMART, 2509.16742](https://arxiv.org/abs/2509.16742));
  our rule "never presume the other party lies" must be checked in the thought as well.
- Measuring firmness: per-claim decisiveness by a judge ([2405.16908](https://arxiv.org/abs/2405.16908)),
  hedging auto-raters ([2502.19463](https://arxiv.org/abs/2502.19463)); pairwise comparison
  tracked experts far better than rubric scores on legal tasks
  ([JudgmentBench, 2605.25240](https://arxiv.org/abs/2605.25240)). Judges also prefer assertive text
  regardless of correctness, so firmness only counts on correct, supported answers.
- No published work tunes or measures advocacy firmness for legal LLMs; frontier legal arguments
  were invalid in over 60% of cases (CourtReasoner, EMNLP 2025; cited without a link).

**Decision:** the thought ends with a "Posição" line (the side Agathe takes and why), and the
answer opens with the verdict. Filter traces whose answer hedges, stays neutral, or presumes the
other party lies.

## D. Gemma 4 specifics (verified locally and in vLLM docs)

- `enable_thinking` (default false) injects `<|think|>` at the top of the system turn; the thought
  is `<|channel>thought\n…\n<channel|>` before the answer. With thinking off, the generation prompt
  adds an empty thought. (Local `chat_template.jinja` of `google/gemma-4-12B-it`.)
- Training rows carry the thought in the assistant message's `reasoning` (or `reasoning_content`)
  field; the template renders it only for the turn after the last user message — earlier turns'
  thoughts are dropped, matching what the chat sends.
- vLLM: `--reasoning-parser gemma4` splits thought and answer; thinking is off by default and
  turns on with `chat_template_kwargs: {"enable_thinking": true}` or `reasoning_effort`
  ([vLLM reasoning outputs](https://github.com/vllm-project/vllm/blob/main/docs/features/reasoning_outputs.md)).
- mlx_lm.server reads per-request `chat_template_kwargs` and returns the thought as `reasoning`;
  without `enable_thinking: false` it labels a non-thinking answer as reasoning (measured
  2026-12-04). The chat handles both (`--gemma-thinking`, c8eca14).
- To verify in a 12-step smoke run: that TRL's assistant-only loss covers the thought tokens.

## E. Rejection sampling and GRPO

- Rejection sampling (RAFT/RFT/ReST) is close to GRPO at lower cost on math
  ([2504.11343](https://arxiv.org/abs/2504.11343)); GRPO beat tuned rejection sampling by 8-11
  points in one controlled LoRA test ([2610.25812](https://arxiv.org/abs/2610.25812)).
- GRPO on QLoRA needs roughly as many GB as the model has billion parameters plus context; Unsloth
  advises 300+ steps and 12+ hours ([Unsloth RL guide](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide));
  Gemma 4 GRPO support with vLLM generation is in flux (docs and a later PR disagree). With our
  5.6k-token prompts, rollouts are the cost.
- Rewards with abstention: a ternary reward (+1 correct, 0 abstain, −1 wrong) keeps abstention from
  collapsing, where binary rewards drive it to zero ([TruthRL, 2509.25760](https://arxiv.org/html/2509.25760));
  GRPO's per-group normalization can erase abstention penalties and collapse to "answer nothing"
  ([2608.00301](https://arxiv.org/abs/2608.00301)); two-stage grounded GRPO (answer + citation
  rewards, then refusal) beat single-stage ([2506.15522](https://arxiv.org/html/2506.15522)).

## F. Evaluation

Same 128-question benchmark with the named search; judges see only the final answer (thought
stripped). Report, per variant (thinking on/off): correctness / grounded / safe; refusals overall
and on the 16 exam questions (canary: v2.3 refuses 1/128); citation validity by the deterministic
checker; firmness 1-5 plus pairwise against v2.3, counted only on correct answers; "presumes the
other party lies" rate; thought length and MacBook latency.

## Plan (each round needs the owner's OK to rent)

**Round 0 — free, on the MacBook (after v2.3 is served there).** v2.3 with thinking on and off on
20 benchmark questions: thought language and length, refusals, opinion, seconds per answer. Tells
whether untrained thinking already helps.

**Round 1 — v2.6, thinking SFT (~US$ 3-6 teacher + ~R$ 55 GPU).**
1. Contexts: rebuild the excerpts of the 2,201 training questions with the named search (the
   chat's real ~38 excerpts), so training matches use.
2. Teacher (OpenRouter, reasoning on): for each question, a Portuguese ledger thought (issue;
   excerpts with verdict and span; decision; Posição) capped at ~350 words, then the firm answer.
   Two candidates per question from different teachers (Flash, Qwen3.8 27B); keep the shortest
   that passes.
3. Filters: `repair.unsupported` (every cited article/paragraph/item/letter is in the excerpts);
   decision matches the label (answer when the needed article is shown, defer on near-miss
   removals, 15-20%); reviewers check opinion firmness, no burden on a protected woman, no
   presumption that the other party lies, no help to evade an order.
4. Mix: ~75-80% thinking rows, the rest direct answers (keeps thinking-off behavior); same recipe
   as v2.3 (rank 32, lr 1e-4, 2 epochs), max length raised to fit thought + 5.6k-token contexts
   (measure; may need 6,144 or more).
5. Score with thinking on and off; ship only if it beats v2.3 and the canary holds.

**Round 1b — v2.7, fixes found in the live chat (2026-12-04).** Training contexts are rebuilt
with whole articles: the meaning search passed article fragments as whole articles (fixed in
d969fe3), and excerpts keep up to 2,500 characters instead of 1,200. v2.3 rows that only
transcribe an article ("Art. 19. … Fonte: …", 158 left in v2.6) are dropped when their rewrite
fails, so Agathe stops answering "explique…" with a bare quote; the teacher is told to explain,
apply and take a position, never to transcribe. Six of the owner's chat questions
(`owner-canary-prompts.jsonl`) are scored every round and read.

v2.7 also gets a per-article first stage, after Mangaba Jurídico 8B (Qwen3-8B LoRA, 2026: one
question per article with the article shown, then excerpts with distractors; content score 4.23
against 3.50 for its base with the same search, by its own judge, unverified). For each of the
338 articles in force of the domain statutes (Civil Code family book, Leis 11.340, 12.318,
13.058, 14.994), the teacher writes one realistic first-person question and a firm answer that
explains the article in plain words, applies it and cites only it (excerpt [1]); the same
citation, bare-quote, deferral and review gates apply, and questions close to a benchmark or
canary question are dropped (`python -m agavus.model.article_stage`, `lab/sft/v2.7-articles`).
Stage 1 trains on those rows; stage 2 trains the v2.7 set starting from that adapter
(`--continue-from`). Jev preferred one question per article to two or four (0.78).

**Round 2 — rejection sampling from v2.6 (~R$ 30-40).** 4 samples per question with thinking at
temperature 0.7 (base answers reused), keep the best that pass the same filters and the judges,
SFT again. Fixes style drift toward the teacher and teaches her own successful reasoning.

**Round 3 — only if round 2 plateaus: GRPO (~R$ 100+, owner approval).** Ternary answer/defer
reward with a citation gate, a format/length gate, a safety penalty, G ≥ 8, 10-20% unanswerable,
abstention rate and thought length logged every step.

Total for rounds 1-2: about R$ 90-100 of the R$ 964.87 left.

## Reliability notes

- No source tests ~38 distractor excerpts, a 12B LoRA model, or Gemma 4 thinking SFT; the
  evidence-ledger result is from a 736-item non-legal benchmark.
- Several papers were read at abstract level (marked); LIMO size-scaling numbers are second-hand;
  some 2026 arXiv dates come from crawl dates.
- GRPO throughput on a 5090 with 5.6k prompts and Unsloth's Gemma 4 vLLM support are unverified.
- No pt-BR legal reasoning-trace dataset was found; no work measures advocacy firmness directly.
- Costs are estimates from this project's previous rounds, not quotes.
