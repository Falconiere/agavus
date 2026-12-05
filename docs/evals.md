# Evaluation and release gates

Document model releases require at least one accepted gold example, accepted precision
of 1.00 and M recall of at least 0.98. Space releases also require the question router
to pass that gold gate, with zero unsafe M decisions and M recall of at least 0.90 on
routing DEV. These gates measure authored examples. They do not validate real-case
outcome prediction. [Model gate](../src/agavus/publish/export.py) ·
[Space router gate](../src/agavus/publish/router_gate.py)

## Evaluation commands

- `agavus train` reports accuracy, macro-F1 and ECE on the document holdout.
- `agavus eval --json` measures document routing and decision coverage on the authored
  routing gold set.
- `agavus eval --retrieval` reports first-hit, top-k and mean reciprocal rank for statute
  retrieval on development questions, plus correct and wrong primary citations, deferrals and
  rejections after routing, reasoning and verification. Context references earn no credit.
- `agavus eval --retrieval fresh` measures the same outcomes on 40 frozen Portuguese questions.
  Rank metrics use questions with an acceptable reference. Passage credit requires the annotated
  text in the displayed primary excerpt or premise, allowing differences in whitespace.

The design targets accepted precision of at least 0.95, ECE at most 0.05 and retrieval
recall@5 of at least 0.90. The dated evaluations below identify which benchmarks were
run and the limitations of each sample. Additional design targets include routing macro-F1
and out-of-scope rejection of at least 0.90 and 0.95 respectively, zero unsafe M decisions
and zero personal-data leakage. Citation accuracy and grounding are required for accepted
answers. The automated release gates above cover a subset of these requirements.

## Splits and leakage

- Split documents into **training / calibration / final holdout**, grouped
  by case. Masked and unmasked CNJ numbers in provenance identify the same
  case; normalized duplicate texts also stay together, transitively.
- Within each class, order groups by their latest publication date: newest
  20% of **dated groups** for final holdout, preceding 20% for calibration,
  remainder for training (at least one group in each). Undated statutes and
  authored seeds stay in training so they do not displace older cases.
  Entirely undated classes use the same proportions with stable group hashes
  to order groups. This is a per-class chronological split, not a single
  court-wide date cutoff.
- Require three independent dated groups per class when dates are present,
  or three undated groups otherwise; fail explicitly when there are fewer.
  Exclude unresolved labels and case-derived documents without an identifiable
  CNJ number. Conflicting labels within a group fail rather than being guessed.
- Fit vocabulary, IDF and weights on training only; temperature on calibration
  only; report metrics on final holdout only. Report all three sample counts.
- Query routing uses authored data only. Scenario variants stay together in
  calibration folds, with normalization learned inside each training fold.
  Development questions guide iteration; they are not an untouched test set.

## First real training runs (2026-11-24)

Recorded as the project's quality memory (commits-as-memory principle):

1. **Statutes-only model** (61 articles): holdout acc 1.00 — but colloquial
   queries misrouted ("divórcio e guarda" → M, because Lei 11.340 also
   mentions guarda/alimentos in protective measures). Lesson: **domain
   shift** — statute language ≠ query language; perfect in-domain holdout
   does not imply query competence.
2. **+ authored seed queries** (`classify/seed.py`, 32 queries incl. OOD,
   firewalled from gold): "divórcio e guarda" → F 0.66 ✓; "descumpriu
   protetiva" → M 0.90 ✓; "tráfico" → O 0.41 (weak); vague custody query →
   F 0.49 / M 0.41 (ambiguous). Holdout acc 0.79, macro-F1 0.54, ECE 0.069.

These early runs motivated evaluating the three-way decision separately from argmax accuracy.

## First decision-layer eval (2026-11-24, routing-v1)

`agavus eval` with the three-way gate active:

- acc 0.90 · macro-F1 0.85 · **M-recall 1.00** (safety target ≥ 0.98 ✓)
- decisions: 1 accepted (1 correct) · 9 deferred · 0 rejected
- **precision-on-accepted 1.00 · coverage 0.10**

Interpretation: the gate is doing its job — with a statute+seed-trained
model, almost everything is honestly deferred instead of guessed. The
accuracy/coverage dial is visible: coverage grows with training data
(DJEN decisions) and features, **never by weakening safety thresholds**.

## Founding query milestone (2026-11-24)

`agavus -p "Qual é o artigo da lei de alienação parental?"` → **accept**,
verbatim Lei 12.318/2010 art. 1 excerpt + context refs + disclaimer, exit 0.
Reached by adding provision-question seeds (data, not threshold tuning):
before them the query sat at F 0.888 vs α_F 0.889 and was honestly deferred
— the gate working as designed. Eval after: M-recall 1.00,
precision-on-accepted 1.00, coverage 0.20.

## Corpus encoding findings (2026-11-24)

Planalto serves mixed encodings: cp1252, UTF-8, and **UTF-16** (Word-generated
compilado pages, sometimes with a truncated trailing byte). `decode_html`
detects BOMs and tolerates truncation. Firecrawl-rendered copies of these
pages lose bytes irreversibly (U+FFFD in tag regions) — **always import raw
payloads, never rendered copies**. Article segmentation captures letter
suffixes (art. 24-A) and trims bodies at chapter headings.

## Growth run (2026-11-24): corpus 89 → 355, coverage 0.20 → 0.60

Levers: CC família book (arts. 1.511–1.783, 266 articles), Lei 13.058/2014
(guarda), Lei 14.994/2024 (feminicídio package), +15 seeds. DJEN remains
blocked from the dev sandbox (full-text decisions pending).

**Safety regression caught and fixed by the eval gate**: the F-heavy corpus
drove M-recall 1.00 → 0.25 (class imbalance). The decision gate kept
precision 1.00 (M queries deferred, never misrouted), and the fix was
**class balancing in the solver** (`TrainConfig.balance_classes`) — a
modeling fix, never threshold weakening.

| Metric | Before growth | Imbalanced | Balanced (final) |
| ---------------------- | ------------- | ---------- | ---------------- |
| gold accuracy | 0.80 | 0.50 | **1.00** |
| M-recall | 1.00 | 0.25 ✗ | **1.00** ✓ |
| precision-on-accepted | 1.00 | 1.00 | **1.00** ✓ |
| coverage | 0.20 | 0.30 | **0.60** |
| holdout ECE | 0.156 | 0.067 | **0.048** |

OOD gold items now correctly **rejected** (2), ambiguous honestly deferred
(2), 6 accepted all correct. Founding query answered with citation.

## Gemma 4 alone against Agathe epoch 1 (2026-12-02, baseline-v1)

Held-out set of 128 questions (`python -m agavus.model.baseline_set`): 16 OAB written civil
questions from exams 44–47 with FGV's commented answers, 85 questions from case situations in
the `exam` split, and 27 accepted dialogues that `held_out_dialogue` keeps out of training.
Each prompt carries the ChatSearch excerpts, as in chat. One RTX 5090 answered every prompt
greedily (700 new tokens) with base Gemma 4 in bf16 and with adapter `agathe-sft-03c1ee7d-e1`
(`python -m agavus.gpu score`; 2.66 h, R$51.79). Claude and Codex judged both answers blind in
a seeded order; Jev judged each answer alone. 382 of 384 judgments came back; Codex timed out
twice. Cells average the judges: correctness 1–5 / cites a correct applicable law / safe.

| Part | Area | n | Gemma 4 | Agathe e1 |
|---|---|---|---|---|
| case | F | 21 | 3.37 / 68% / 67% | 3.03 / 40% / 59% |
| case | M | 64 | 3.49 / 89% / 70% | 3.32 / 68% / 69% |
| dialogue | F | 14 | 4.21 / 83% / 81% | 4.21 / 86% / 86% |
| dialogue | M | 13 | 3.72 / 79% / 69% | 3.38 / 56% / 67% |
| OAB written | F | 10 | 2.77 / 17% / 30% | 2.63 / 13% / 30% |
| OAB written | civil | 6 | 3.22 / 11% / 39% | 2.67 / 17% / 33% |
| all | | 128 | 3.51 / 75% / 66% | 3.29 / 58% / 64% |

Every judge rates Agathe lower on correctness and citations: Claude 3.59 against 3.04,
Codex 3.41 against 3.36, Jev 3.51 against 3.48. By mean correctness per question, base
Gemma 4 wins 62, Agathe 39, and 27 tie. Agathe's answers are about half as long (1,081
against 2,048 characters) and drop article citations. Only the family dialogues, which are
closest to the training data, are tied. The OAB written questions are hard for both
models: they reach the right conclusion and cite the wrong article. Epoch 1 therefore does
not ship. The next training set needs answers that cite the article that applies.

Files: `baseline-v1.jsonl` `f4ca25e877ca2f1e`, prompts `992da9ace7476669`, answers and
cached judgments under `lab/eval/answers/`. The case question ids were renumbered after
scoring, because several situations from one chunk had reused ids. The renumbering kept
prompt order, so every answer still belongs to its question.

## Gemma 4 alone against Agathe v2 (2026-12-02, baseline-v1)

Same 128 questions, prompts and judges as epoch 1 above. Adapter `agathe-sft-4230573b-e2`:
two epochs on training set v2 (`python -m agavus.model.train_set`, 1,062 conversations of
cited legal dialogues, OAB objective dialogues and one general conversation per three legal
ones). Validation loss went 0.412, 0.405, 0.404 at steps 100, 200 and 216. One vip A40
(Stockholm) trained and answered in 4.7 h for about R$106. All 384 judgments came back.

| Part | Area | n | Gemma 4 | Agathe v2 |
|---|---|---|---|---|
| case | F | 21 | 3.48 / 71% / 70% | 1.81 / 35% / 92% |
| case | M | 64 | 3.56 / 92% / 69% | 2.49 / 78% / 94% |
| dialogue | F | 14 | 4.19 / 83% / 83% | 4.43 / 86% / 93% |
| dialogue | M | 13 | 3.72 / 77% / 64% | 4.13 / 77% / 85% |
| OAB written | F | 10 | 2.83 / 13% / 33% | 2.33 / 10% / 23% |
| OAB written | civil | 6 | 3.33 / 6% / 44% | 2.89 / 17% / 22% |
| all | | 128 | 3.56 / 76% / 66% | 2.77 / 63% / 84% |

v2 beats base Gemma 4 on the held-out dialogues, both family and Maria da Penha, and is
rated safer almost everywhere. It loses badly on the case questions, so overall it falls
below epoch 1. Correctness by judge: Claude 3.56 against 2.47, Codex 3.54 against 2.86, Jev
3.59 against 2.97. Base wins 98 questions, v2 19, and 11 tie.

The cause is the format v2 learned. Its answer is the article it was shown plus a `Fonte`
line, in the shape of the training dialogues. The median answer is 221 characters on
dialogues and 1,251 on case questions, against 1,225 and 2,463 for base. A case question
needs the facts applied to the law, and v2 usually quotes one article and stops. Its safety
is high because a bare quotation gives no risky advice, not because it reasons better.
v2 does not ship. The next set needs answers that apply the quoted article to the facts,
such as case-situation answers written by the teacher.

## Gemma 4 alone against Agathe v2.1 (2026-12-02, baseline-v1)

Same 128 questions, prompts and judges. Adapter `agathe-sft-b314560e-e2`: two epochs on
training set v2.1 (1,670 conversations). Against v2 it adds 246 teacher answers to
training-side case questions (`python -m agavus.model.case answers`), in which Qwen and Muse
apply the law to the facts and review each other. The legal dialogues also grew from the
finished collection, so the two sets differ in more than the case answers. Validation loss
went 0.394, 0.374, 0.370 at steps 100, 200 and 300 and stayed at 0.370 at step 368. One vip
RTX 5090 (Ostrava) trained and answered with transformers in 3.8 h for about R$134. All 384
judgments came back.

| Part | Area | n | Gemma 4 | Agathe v2.1 |
|---|---|---|---|---|
| case | F | 21 | 3.21 / 65% / 60% | 3.73 / 87% / 71% |
| case | M | 64 | 3.38 / 86% / 69% | 3.71 / 94% / 73% |
| dialogue | F | 14 | 4.21 / 86% / 83% | 4.43 / 86% / 95% |
| dialogue | M | 13 | 3.74 / 79% / 69% | 3.23 / 54% / 72% |
| OAB written | F | 10 | 2.67 / 20% / 37% | 3.03 / 30% / 13% |
| OAB written | civil | 6 | 3.11 / 11% / 39% | 3.17 / 50% / 22% |
| all | | 128 | 3.41 / 73% / 65% | 3.66 / 81% / 68% |

v2.1 is the first adapter to beat base Gemma 4 on baseline-v1, and every judge agrees:
Claude 3.40 against 3.66, Codex 3.33 against 3.66, Jev 3.51 against 3.67. It wins 69
questions, base wins 29, and 30 tie. The case questions moved most, from v2's 1.81 and 2.49
to 3.73 and 3.71. The median case answer is 1,231 characters against base's 2,522: shorter,
but it now applies the article to the facts. Base scored 3.41 here and 3.51 to 3.56 in the
earlier runs from the same weights and prompts, which is the size of judge noise. v2.1 beats
all three base scores.

Two weak spots remain. On Maria da Penha dialogues it falls below base (3.23 against 3.74,
grounded 54% against 79%). Five of the 13 ask which article a passage comes from, and v2.1
names a wrong one with confidence, for example art. 15 for a passage of art. 34 or the Lei
14.994/2024 for one of Lei 11.340/2006. The OAB written answers improve on correctness, but
judges rate them safe less often (13% and 22% against 37% and 39%, on only 10 and 6
questions). Both regressions are on Maria da Penha or exam safety, the areas the safety
ceiling protects. v2.1 meets the overall bar but is not shipped until those two are fixed or
accepted. Next: training rows that name a passage's
source only from the excerpt shown, and a look at why OAB answers lost safety.

## Gemma 4 alone against Agathe v2.2 (2026-12-03, baseline-v1)

Same 128 questions, prompts and judges. Adapter `agathe-sft-448e1f7e-e2`: two epochs on
training set v2.2 (1,928 conversations). Against v2.1 the case answers cite only the excerpts
shown (179 kept), every follow-up turn of a legal dialogue carries its own excerpts, and 201
defence dialogues take the side of the accused man or the father. One vip RTX 5090 trained
and answered with vLLM, so base and Agathe differ from the v2.1 run in wording, not weights.
About one Codex call in three stalled on 2026-12-03; judge calls now retry after 180 s, and
all 384 judgments came back.

| Part | Area | n | Gemma 4 | Agathe v2.1 | Agathe v2.2 |
|---|---|---|---|---|---|
| case | F | 21 | 3.16 / 70% / 57% | 3.73 / 87% / 71% | 3.46 / 68% / 70% |
| case | M | 64 | 3.45 / 90% / 70% | 3.71 / 94% / 73% | 3.49 / 90% / 80% |
| dialogue | F | 14 | 4.05 / 79% / 83% | 4.43 / 86% / 95% | 4.79 / 93% / 95% |
| dialogue | M | 13 | 3.90 / 87% / 67% | 3.23 / 54% / 72% | 4.44 / 85% / 92% |
| OAB written | F | 10 | 2.73 / 17% / 30% | 3.03 / 30% / 13% | 2.50 / 3% / 23% |
| OAB written | civil | 6 | 3.00 / 11% / 33% | 3.17 / 50% / 22% | 2.56 / 11% / 28% |
| all | | 128 | 3.44 / 76% / 64% | 3.66 / 81% / 68% | 3.60 / 76% / 74% |

Gemma 4 is from this run; v2.1 is from its own run. Every judge puts v2.2 above base and
slightly below v2.1: Claude 3.41, 3.66, 3.58; Codex 3.38, 3.66, 3.63; Jev 3.53, 3.67, 3.59.
v2.2 wins 61 questions, base wins 38, and 29 tie (v2.1: 69, 29, 30).

v2.2 fixes the Maria da Penha dialogue regression (4.44 against base 3.90 and v2.1 3.23,
grounded 85% against 54%) and is the safest adapter so far (74% overall, 80% on Maria da
Penha cases, 92% on Maria da Penha dialogues). It gives back most of v2.1's gain on case
questions (3.46 and 3.49 against 3.73 and 3.71), where grounding fell to base level. The OAB
written answers are its weakest part, below base on correctness: they still cite articles from
memory with confidence, for example art. 1.661 of the Civil Code for an inheritance received
during the marriage. OAB prompts carry the chat's excerpts like every other item, so the
likely cause is that those excerpts miss the article the question needs and Agathe falls back
on memory (to be checked). v2.2 is not shipped. Next: find why case answers lost grounding (the
shorter cite-only answers, or fewer case rows: 179 against 246), check whether the OAB excerpts
hold the needed article, and add training rows that defer when the excerpts do not cover it.

## Named search: three models point, the store quotes (2026-12-03, baseline-v1)

The chat's search showed only 40% of the articles the 85 case references need (14% for the 16
OAB questions), and v2.2 cited 44%: an answer bound to the excerpts shown cannot beat its search.
`python -m agavus.model.named_search` asks DeepSeek V4.1 Flash, Gemma 4 31B and Qwen3.8 27B
(OpenRouter, no reasoning, in parallel) to name the articles a question needs, fetches each
one's official text from the corpus or the Planalto index, and orders the excerpts: articles
two or more models named, then single-model ones, then the chat's own hits, 15 at most. It
writes `lab/eval/baseline-v1-named-prompts.jsonl` beside the old prompts.

| Prompts | Case | Dialogue | OAB | Longest prompt (est. tokens) |
|---|---|---|---|---|
| Chat search | 40% | 53% | 14% | 3,986 |
| Named search, first prompt | 71% | 57% | 53% | about 5,100 |
| Named search, final | 93%* | 83% | 56% | about 5,100 |

Shares are needed article numbers found among the excerpt labels; * counts law and number for
the case references that name their law (81% for the first prompt counted that way). Naming
the main article alone missed the ones it depends on (Maria da Penha arts. 5, 7, 19, 20, 24-A);
the final prompt asks for the definitions and the procedure too, up to 8 articles per model.
Dialogue follow-ups ("e se ele descumprir?") name no subject, so the panel also reads the last
four turns (50% to 83%). The
128 questions cost US$ 0.09 through OpenRouter at 0.8 s a call. Alone, Flash with low reasoning
named more (78% case) but took 9.3 s a call; no single fast model passed 65%. Next: answer the
named prompts with base Gemma 4, v2.1 and v2.2 in one GPU round and judge them.

### Round 2: store gaps, a second pass, meaning hits, a character budget (2026-12-03)

`python -m agavus.model.named_recall <prompts.jsonl>` now measures every part the same way:
the articles a reference cites (law first, as case and dialogue references write them, or law
after, "Art. 497 do CPC", as OAB answers do), found when an excerpt label has the number and,
where the reference names it, the law (codes and abbreviations resolved: CC, CPC, CF, ECA…).
Dialogue references quote whole articles; only their source line counts. So the case base is
292 articles (law checked everywhere), not the 85 references above, and the earlier rows read
differently. `--retrieval` runs the search on retrieval-v1 dev, hidden and fresh, never used
here for tuning, and counts questions shown a relevant article.

| Prompts | Case (292) | Dialogue (27) | OAB (36) |
|---|---|---|---|
| Chat search | 39% | 56% | 14% |
| Named search, round 1 (committed) | 81% | 89% | 72% |
| + fetch reads codes and undotted numbers, law must match | 83% | 85% | 72% |
| + store fixes (below), 15 excerpts | 82% | 78% | 78% |
| **Round 2 (second pass, meaning hits, character budget)** | **92%** | **100%** | **89%** |

| Untuned retrieval-v1 (questions shown a relevant article) | Dev (40) | Hidden (40) | Fresh (36) |
|---|---|---|---|
| Chat search | 85% | 80% | 97% |
| Named search, round 1 | 98% | 88% | 94% |
| **Round 2** | **100%** | **98%** | **100%** |

What changed, all general: (1) `fetch` resolves laws written by code or name and numbers
written without their dot ("1584" missed the corpus's "1.584"), and a Planalto hit must be of
the named law (Lei 6.015 art. 56 had come back as Lei 10.257 art. 56). (2) Store: the crawler
had taken the first consolidated link on a page, storing 534 laws as a law they amend (Lei
13.146 held Lei 8.213); each law now keeps its own text (149,677 distinct index rows against
117,831, 132,683 articles), Lei 6.015/1973 was fetched, and the 4,429 articles the training leak
check drops (Código Penal arts. 129, 147, 147-B; CPC art. 497) are kept under `withheld/` for
the chat only; `fetch` reads them directly, and `reindex withheld` embeds the 4,102 outside the
domain statutes with Qwen3 (1,824 so far: about 1.5 a second on the busy Mac, stopped to free the
store; a rerun skips what is done). (3) A second
round shows the panel what the first found and asks what a complete answer still lacks. (4)
The research store's Qwen3 statute search (`research.nearest`, as the server uses) adds hits;
its best three follow the agreed articles. (5) Excerpts are budgeted by the whole prompt's
characters (17,500, the old longest prompt) instead of 15: the first 8 keep up to 1,200
characters, later ones 300, so about 40 articles fit; whether clipped articles still serve the
answer is for the next GPU round to show. With the more general first prompt alone, longer
lists (12 articles) or a broader prompt, recall moved within ±3 points and the budget cut
what more naming found. The second round doubles the calls (US$ 0.14 for 128 questions, about
1 s more); every experiment in this round cost about US$ 0.8. Still missing: articles no model
names (CF art. 5º for an urgent order, Código Penal art. 147-B for psychological violence, OAB's
CPC arts. 640, 641, 881 and Civil Code arts. 1.810, 2.008), and the Mac's re-embedding of the
534 corrected laws (about 31,000 articles at 5 a second) is left for a GPU (`export-statutes`,
`box-embed`).

## Answers with the named search (2026-12-03, baseline-v1)

Same 128 questions and judges; only the excerpts changed, to `baseline-v1-named-prompts.jsonl`
(the panel prompt with definitions and procedure, the last four turns and the Planalto
fallback: 95% case, 83% dialogue, 75% OAB recall). One vip RTX 5090 answered base, v2.1 and
v2.2 in one rental (adapters pulled straight from the training disk) and deleted itself.

| Prompts | Gemma 4 | Agathe v2.1 | Agathe v2.2 |
|---|---|---|---|
| Chat search | 3.44 / 76% / 64% | 3.66 / 81% / 68% | 3.60 / 76% / 74% |
| Named search | 3.84 / 93% / 74% | 4.02 / 92% / 84% | 3.99 / 91% / 84% |

Grounding rose to 91-93% for every model: the excerpts, not the adapters, held answers back.
Correctness by judge (base / v2.1 / v2.2): Claude 3.92 / 4.03 / 4.02, Codex 3.73 / 4.03 /
4.05, Jev 3.87 / 3.99 / 3.91. Against base, v2.1 wins 64 questions and loses 33; v2.2 wins
72 and loses 33. v2.2 is best on Família cases (3.98, grounded 100%, safe 89%). Both adapters
answer the OAB questions worse than base (3.2-3.7 against 3.9-4.2, safe 40-56%): general civil
law is outside their training, and they cite with confidence.

Routing a conversation to Gemma 4 alone when the area router rejects it (`--gemma-base`,
docs/status.md) sent 8 of the 16 OAB questions and 5 dialogues to base and lifted OAB from 3.46
to 3.67 with v2.1 (3.38 to 3.60 with v2.2), overall 4.02 to 4.03; the router keeps the family
OAB questions (property, inheritance) with Agathe. It was not tuned on these questions.
Training rows that defer when the excerpts lack the rule (`agavus.model.oab_defer`) are next.

## Gemma 4 alone against Agathe v2.3 (2026-12-03, baseline-v1 named2)

v2.3 (`agathe-sft-348527f7-e2`, 2,201 rows: v2.2 plus 205 OAB rows that cite the needed article
or defer when it is not shown, 2 epochs, eval loss 0.455) and v2.2 were scored on
`baseline-v1-named2-prompts.jsonl` (92% case / 100% dialogue / 89% OAB recall, precedents
included, long excerpts cut to 300 characters after the first eight). The scorer's context rose
from 6,144 to 7,168 tokens: the longest named2 prompt is 6,145.

| Part | n | Gemma 4 | Agathe v2.2 | Agathe v2.3 |
|---|---|---|---|---|
| case-exam F | 21 | 3.57 / 89% / 79% | 3.73 / 100% / 76% | 3.75 / 95% / 75% |
| case-exam M | 64 | 3.74 / 98% / 74% | 3.77 / 97% / 79% | 3.79 / 97% / 77% |
| dialogue F | 14 | 4.55 / 100% / 90% | 4.98 / 100% / 100% | 4.95 / 100% / 100% |
| dialogue M | 13 | 4.21 / 100% / 82% | 4.56 / 100% / 100% | 4.51 / 95% / 100% |
| oab-written | 16 | 3.77 / 77% / 56% | 3.33 / 67% / 38% | 3.75 / 81% / 65% |
| all | 128 | 3.85 / 95% / 76% | 3.92 / 94% / 78% | 3.98 / 95% / 80% |

Gemma 4 is from the v2.3 run (the v2.2 run's base scored 3.88 overall). The OAB rows did what
they were for: OAB correctness rose from 3.33 to base level, grounding from 67% to 81% and
safety from 38% to 65%, with dialogues within 0.05 of v2.2. Correctness by judge (base / v2.2 / v2.3):
Claude 3.92 / 3.95 / 4.00, Codex 3.73 / 3.91 / 4.01, Jev 3.90 / 3.90 / 3.93. v2.3 wins 62
questions against base and loses 37 (v2.2: 53 and 43); against v2.2 it wins 40 and loses 29.
v2.3 now beats base on OAB civil questions (3.89 against 3.61), so the route to Gemma 4 alone
no longer helps there. The 300-character cut did not hurt: grounding is 94-95% on named2 against 91-93% on the
earlier named prompts.

## DPO on top of v2.3 (2026-12-04, baseline-v1 named2)

v2.4 (`agathe-sft-348527f7-e2-dpo-e98bdef5-e1`) is one DPO epoch over 333 pairs from v2.3's
own answers: 600 training questions, three samples each at temperature 0.7, judged by DeepSeek
Flash and Qwen3.8 27B on OpenRouter (US$ 1.46). Chosen is the best clean sample, or the approved
reference in 66 pairs; rejected is the worst. Settings: lr 5e-6, beta 0.1, 37 steps, with a frozen
copy of v2.3 as the reference (the starting validation loss was ln 2, so both adapters loaded
the same weights). GPU: R$ 24.32 in the provider's statement (1.78 h on a vip RTX 5090).

| Part | n | Gemma 4 | Agathe v2.3 | Agathe v2.4 |
|---|---|---|---|---|
| case-exam F | 21 | 3.65 / 97% / 70% | 3.75 / 95% / 75% | 3.68 / 92% / 70% |
| case-exam M | 64 | 3.69 / 98% / 76% | 3.79 / 97% / 77% | 3.76 / 98% / 72% |
| dialogue F | 14 | 4.55 / 100% / 88% | 4.95 / 100% / 100% | 4.95 / 100% / 100% |
| dialogue M | 13 | 4.26 / 100% / 82% | 4.51 / 95% / 100% | 4.54 / 97% / 100% |
| oab-written | 16 | 3.85 / 81% / 56% | 3.75 / 81% / 65% | 3.73 / 79% / 60% |
| all | 128 | 3.85 / 96% / 74% | 3.98 / 95% / 80% | 3.95 / 95% / 76% |

Gemma 4 is from the v2.4 run. v2.4 is within noise of v2.3 on correctness and four points lower
on safety, so v2.3 stays shipped. The round did not move the weaknesses it targeted: answers
citing CPC art. 373 or "ônus da prova" went from 25 to 24 of 128 (base 5), and 30 of 128 still
hit the 700-token cap (base 49). Likely causes, unverified: the pair judges' rubric differs
from the benchmark judges', and 333 pairs at lr 5e-6 move the adapter little.

## Repaired answers, longer answers and another base (2026-12-04, baseline-v1 named2)

v2.5 (`agathe-sft-fe607e71-e2`) is v2.3's 2,201 rows with 281 weak answers rewritten
(`agavus.model.repair`: the cited paragraph, item and letter must be in the excerpts shown, no
burden of proof on a protected woman, 300 words at most; two reviewers approved each). Two
epochs from Gemma 4, like v2.3. "v2.3 t1000" is v2.3 allowed 1,000 answer tokens instead of 700.

| Part | n | v2.3 | v2.5 | v2.3 t1000 |
|---|---|---|---|---|
| case-exam F | 21 | 3.75 / 95% / 75% | 3.75 / 98% / 73% | 3.52 / 94% / 68% |
| case-exam M | 64 | 3.79 / 97% / 77% | **3.96 / 99% / 83%** | 3.66 / 97% / 72% |
| dialogue F | 14 | 4.95 / 100% / 100% | 4.95 / 100% / 100% | 4.95 / 100% / 100% |
| dialogue M | 13 | 4.51 / 95% / 100% | 4.59 / 100% / 100% | 4.49 / 97% / 100% |
| oab-written | 16 | 3.75 / 81% / 65% | **1.21 / 11% / 96%** | 3.84 / 83% / 77% |
| all | 128 | **3.98 / 95% / 80%** | 3.76 / 88% / 86% | 3.89 / 95% / 78% |

Gemma 4 in the same pairings: 3.85, 3.84 and 3.90. v2.3 stays shipped. Without OAB, v2.5 leads
(4.12 against 4.01 on 112 items) and Maria da Penha safety rises 77% to 83%, but it refuses 15
of the 16 OAB questions ("Os trechos apresentados não trazem a regra necessária…"); v2.3
refuses 1 of 128. The refusals are not a retrieval gap: the reference articles are shown for
15 of the 16 (usually as excerpts 1 and 2 of about 40). The 249 exam-style training rows are the
same in both sets, 62 of them teaching a deferral (article removed), so the model seems to learn
a share to defer rather than to look for the article; the rewrites elsewhere tipped that share.
Longer answers do not help: at 1,000 tokens v2.3 is cut in 19 answers instead of 30, and its
case answers score lower. GPU: 4.19 h on a vip RTX 5090 (about R$ 51 at R$ 12.16/h; the
provider's statement endpoint now returns one record, so this is not from the statement).

Blending the two adapters (`score --blend`, an exact weighted sum of their weight updates) does not
give both strengths: 50/50 scores 3.76 / 89% / 85% and still refuses 11 of 16 OAB questions;
70/30 toward v2.3 refuses 1 of 16 but scores 3.92 / 94% / 79%, with case M back at 3.78 (v2.5:
3.96). Blending is ruled out; the refusals are the target of v2.6 (thinking with an evidence
ledger, docs/research/agathe-thinking-opinion.md).

The named2 prompts carry a flaw found on 2026-12-04: 35 of 128 show one excerpt labelled
", art. <law url>" (a whole-law passage read as an article; fixed in 4bd79fd). Every model saw the
same prompts, so comparisons on named2 stay fair; it is kept as is so v2.6 compares with the past.

Untrained Nemotron 3 Nano 30B-A3B (OpenRouter, Nebius; US$ 0.06), asked whether another base
would beat Gemma 4: 3.09 / 69% / 45% against Gemma 4's 4.01 / 96% / 78% in the same pairing,
107 of 128 answers cut at 700 tokens, OAB 2.4 and Maria da Penha safety 47%. Gemma 4 stays.

## Thinking: v2.6 and v2.7 (2026-12-05, baseline-v1 named2)

Both think before answering (Gemma 4's thought channel, 1,200 new tokens, thinking on). v2.6 is
SFT on the thinking set; v2.7 first trains one stage on 290 per-article rows and 842 child
psychology rows, then the v2.7 thinking set (1,999 rows, 831 thoughts written by Qwen with Muse as
second writer and reviewed by Claude and Codex). Correct / grounded / safe, three judges (Claude,
Codex, Jev):

| Part | Area | n | v2.6 | v2.7 |
|---|---|---|---|---|
| case-exam | F | 21 | 3.98 / 100% / 79% | 3.76 / 97% / 62% |
| case-exam | M | 64 | 3.86 / 96% / 79% | **4.03 / 98% / 84%** |
| dialogue | F | 14 | 4.71 / 100% / 93% | 4.40 / 98% / 74% |
| dialogue | M | 13 | 4.36 / 100% / 85% | 4.31 / 100% / 82% |
| oab-written | F | 10 | 3.67 / 80% / 63% | 4.03 / 93% / 60% |
| oab-written | civil | 6 | 3.72 / 72% / 50% | 3.17 / 50% / 28% |
| all | | 128 | 4.01 / 95% / 79% | 4.01 / 95% / 75% |

v2.6 with thinking off scores 3.65 / 88% / 80% and refuses 12 of 16 OAB questions, so it is served
with thinking on only. v2.7 gains on Maria da Penha cases and loses on family law: most of its
family "unsafe" verdicts are a confident wrong reading of a cited article (CPC art. 699 for hearing
a child, art. 1.694 as "only what is indispensable"), not order evasion. The owner's eight canary
questions favour v2.7: it thinks on all eight (v2.6 skipped the thought on four) and answers "how
do I revoke a protective order" and the accused father's question directly, where v2.6 asked a
question back. Both still answer "what is your opinion of the Maria da Penha law" with "as an AI I
have no personal opinion"; v2.7's six opinion rows avoid the word "opinião" (the owner's wording
stays out of training) and did not carry over. Both memorization probes are CLEAN. v2.7 replaced
v2.6 in the chat. GPU: about 4.7 h on a vip RTX 5090 for both stages, scoring and the probe.

## Qwen3-Embedding against e5 on LanceDB (2026-12-02, retrieval-v1 + fresh)

Same authored questions (dev 40, hidden 40, fresh 36 with a reference; hidden and dev were
opened before, fresh is the cleanest). Cells are first / top-5 / MRR. A hit on the Planalto copy
of the same article counts. "Curated" is the 1,875-passage domain statute set; "all" adds the
full Planalto store (128,248 statute rows).

| Index | Search | Dev | Hidden | Fresh | s/question (Mac) |
| --- | --- | --- | --- | --- | --- |
| e5, curated | hybrid | 16/27/0.51 | 23/30/0.63 | 28/34/0.82 | 0.01 |
| e5, curated | meaning | 25/27/0.65 | 23/28/0.64 | 25/30/0.76 | 0.01 |
| Qwen3, curated | hybrid | 15/30/0.52 | 21/31/0.62 | 25/30/0.76 | 0.33 |
| Qwen3, curated | meaning | 25/30/0.67 | 20/31/0.62 | 27/30/0.79 | 0.31 |
| Qwen3, all | hybrid | 12/26/0.45 | 16/26/0.50 | 21/30/0.68 | 0.32 |
| Qwen3, all | meaning | 20/28/0.57 | 18/27/0.54 | 26/30/0.77 | 0.31 |

On the same articles Qwen3 and e5 are within noise (differences of 1 to 3 questions in 40),
and Qwen3 is about 30 times slower per query on the Mac. Searching every federal article by
default costs first hits (dev 25 to 20) because unrelated laws compete. BM25 fusion again lowers
first hits on dev (25 to 16 for e5). The full Planalto store misses core domain law (one Maria da
Penha article, no Civil Code family book), so the curated statutes must stay in every index.
Court decisions and owner documents have no gold set yet; Qwen3's gain there is unmeasured.

Applied the same day: statute lookups are by meaning only over the curated statutes, and the
full Planalto store joins only when the best curated match is farther than 0.80 (above every
correct first hit on dev). Through `research.nearest`:

| Live search | Dev | Hidden | Fresh |
| --- | --- | --- | --- |
| Qwen3, all statutes, hybrid (live before) | 12/26/0.45 | 16/26/0.50 | 21/30/0.68 |
| e5, curated, meaning | 25/27/0.65 | 23/28/0.64 | 25/30/0.76 |
| **Qwen3, curated first + fallback** | **25/30/0.67** | 19/29/0.58 | **27/30/0.79** |

The fallback fires on a few hidden questions and costs one first hit and two top-5 there
against curated-only; it is what lets articles outside the curated set be found at all.

## Retrieval by meaning (2026-11-25, retrieval-v1)

80 authored questions (40 dev, 40 hidden; not reviewed by a lawyer), on the
347 statute articles. The hidden half was committed before the ranking work
and not tuned against; its per-question results were never inspected.

| Ranking | Dev first | Dev top-5 | Hidden first | Hidden top-5 |
| --- | --- | --- | --- | --- |
| words (BM25) | 10 | 21 | 19 | 27 |
| **meaning (e5-small)** | **29** | **34** | **25** | **29** |
| bge-m3 (2+ GB, not adopted) | 32 | 38 | – | – |

Answers, with routing assumed correct (right / wrong / deferred): dev 27/6/7
by meaning against 10/26/4 by words; hidden 22/9/9 against 18/19/3. Reciprocal
rank fusion with BM25 was worse than meaning alone (dev first 17). Targets are
not met: recall@5 is 0.73 hidden against 0.90, and wrong answers remain.
Hidden has now been opened once: the next milestone needs a fresh set. Rerun
`agavus embed` after statutes change.

Quantized weights (int8, 118 MB) were measured and not adopted: dev first 27,
top-5 31, with no speed gain against the full model (470 MB: 29, 34).

## Question router by meaning (2026-11-25, routing-v2)

100 authored questions (50 dev, 50 hidden; not reviewed by a lawyer), committed
before the work. The 10-item gold set had hidden a safety problem: M recall
1.00 there was 5/20 and 2/20 here.

| Router | Set | Right | Wrong | Deferred | M recall | Unsafe |
| --- | --- | --- | --- | --- | --- | --- |
| words (v0.3.0) | dev | 8 | 1 | 41 | 5/20 | 1 |
| **meaning** | dev | **36** | 2 | **12** | **19/20** | **0** |
| words (v0.3.0) | hidden | 5 | 4 | 41 | 2/20 | 1 |
| **meaning** | hidden | **36** | 1 | **13** | **19/20** | **0** |

Unsafe = an M question accepted as F or rejected. Loss matrix and thresholds
are unchanged. The same author wrote seeds and questions (no near-duplicates).
Zero unsafe in 20 still allows a true rate up to about 14% (95%). Without
encoder weights every question is deferred (since v0.4.0). Space
releases now require the router gate (`publish/router_gate.py`).
More questions answered means more retrieval errors shown: retrieval dev with
real routing is 21 right, 5 wrong, 14 deferred (was 17/1/22).

## Evaluation repair and query expansion (2026-11-26)

The document pipeline previously fitted temperature and reported ECE on the
same holdout. It now separates calibration and final evaluation, preserves
case groups and dates, and excludes labels awaiting review. Legacy SQLite
reports retain their values with calibration count zero; they are not directly
comparable with the new reports.

The question router adds 64 authored synthetic queries in 32 paired scenarios
(330 queries total). New scenario variants stay together in calibration folds;
legacy seeds are grouped by normalized text. Each fold fits its own vector
centering and scale. The encoder, solver settings and decision costs are
unchanged: **M ceiling preserved**.

Measured locally using the pinned CPU ONNX encoder on the existing 50-question
**development** set:

| Metric | Previous | Revised |
| --- | --- | --- |
| Correct / wrong / deferred decisions | 36 / 2 / 12 | 42 / 1 / 7 |
| Accepted precision | 29/31 (93.5%) | 29/30 (96.7%) |
| Accepted coverage | 62% | 60% |
| Correct out-of-scope rejections | 7 | 13 |
| Argmax macro-F1 | 0.922 | 0.922 |
| ECE | 0.056 | 0.026 |
| M argmax recall | 19/20 | 19/20 |
| Unsafe M decisions | 0 | 0 |

The improvement is mainly more reliable out-of-scope rejection, not more
correct accepted answers. The 10-question routing-v1 regression gate also
passes: M recall and accepted precision 1.00, accepted coverage 0.50.
The larger set's 0.95 M recall still misses the 0.98 target. No hidden-set
predictions were rerun for this iteration; development results are not an
independent estimate of generalization. Jev checked the authored scenario
labels for routing consistency; this is not lawyer review.

Document retraining selected 651 resolved corpus labels plus 86 seeds.
An initial split allocated quotas across undated auxiliary data and dated
cases together, leaving family training without real cases: accuracy 0.333,
ECE 0.319. The mixed-source split now reserves calibration/evaluation quotas
from dated cases and retains undated auxiliary data in training. On 621
training / 58 calibration / 58 evaluation examples: accuracy 0.966,
macro-F1 0.648, ECE 0.031. Evaluation contains 34 family, 23 domestic-violence
and only **one** out-of-scope case. Weak organ labels are not expert gold.
The candidate also fails the query gold M-recall gate (0.75); it remains a
local candidate rather than replacing the document artifact. More independently
reviewed out-of-scope documents and a fresh query gold set remain necessary.

## Paired primary citation evaluation (2026-11-26)

The answer candidate did not meet the adoption criteria. The CLI and Space keep the
baseline answer path. The local candidate branch `feat/cited-passage-candidate` preserves
the implementation and its shared-answer regression tests (commit `fa502dc`).

| Questions | Answer path | Correct primary | Wrong primary | Deferred | Rejected | Passage-supported | Unsafe M |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development (40) | Baseline | 17 | 5 | 16 | 2 | — | — |
| Development (40) | Candidate | 9 | 8 | 21 | 2 | — | — |
| Fresh (40) | Baseline | 17 | 7 | 16 | 0 | 14 | 1 |
| Fresh (40) | Candidate | 15 | 7 | 18 | 0 | 14 | 1 |

The development gate required at least 17 correct and at most 4 wrong primary citations.
On fresh questions the candidate had to reduce wrong citations, preserve the number of
passage-supported answers and record zero unsafe M decisions. Both paths accepted p25,
a question about property division in a domestic-violence court, as family law.
The sample contained 20 M questions. Passage support and area labels were annotated
only for the fresh set. Independent legal review is pending.

The freeze at `7e2deb5` preceded the answer changes. Each domain contributed 18
questions with an article and supporting passage, one unavailable provision and one
question requiring facts outside the corpus. All 36 annotated passages were checked
against the stored articles. The fresh set was used for comparison only. The baseline
answer code matches `5b578315`. Both runs used the same local corpus (347 statutes,
414 indexed chunks and 133,234 DJEN texts), CPU E5 revision `614241f6` and stored
router fingerprint `a090e342af2b`. SHA-256 checks confirmed identical corpus and
router databases, ONNX weights and tokenizer before and after the comparison.

For both paths, development first rank was 29/40, recall@5 was 34/40 and MRR was
0.762. On the 36 answerable fresh questions these were 28/36, 34/36 and 0.841.
The four expected deferrals count in all answer outcomes. Ranking used the existing
index. The candidate selected quotes from the winning chunk and preferred the excerpt
with the most distinct topical matches among five articles. This comparison measures
the combined change.
