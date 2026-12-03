# LLM lab — learn by building a tiny legal language model

Status: **approved 2026-11-25; steps 1–4 done (CPU, GPU repeat 2026-11-26). Goal changed
2026-11-27: Agathe becomes a small chat model built from scratch (§9).**
Agathe is the lab’s first named model, a small causal transformer trained to predict the next token.
The lab is isolated from user answers.

## 1. Goals and non-goals

Goals, in order:

1. Learn the stack by building it: tokens, loss, sampling, backprop,
   attention, multitask training, evaluation, GPU training.
2. **Build Agathe into a small chat model from scratch, following the recipe of open chat
   models such as Qwen (§9): our own tokenizer, architecture, pretraining and chat tuning.**
   No pretrained weights. Owner decision 2026-11-27.
3. Test one hypothesis: **a shared transformer body with a class head routes
   queries better than TF-IDF + logreg, without losing M recall.**

Non-goals:

- Matching Qwen's quality: that takes trillions of tokens. Expect GPT-2-level fluency with
  frequent factual errors.
- Replacing the live router or changing `answer/`, `decide/` or the Space. Agathe's answers
  are lab output, never user answers, until a separate design change after evaluation.

### Addendum 2026-11-29 — pt-BR fluency workstream (owner authorized)

The owner authorized a **separate workstream** (Agathe conversational, pt-BR fluency;
specs in `docs/research/pt-br-*`, workspace `/Volumes/Projects/ptbr-fluency/`) that
**fine-tunes pretrained open weights** (Gemma-3-12B-it) on GPU Brasil. This is an explicit
exception to goal 2's "no pretrained weights" for THIS workstream only; the from-scratch
legal Agathe lab above is unchanged.

Conditions (the lab's safeguards stay):

- Data: GigaVerbo-v2 SFT `general` (Apache-2.0) admitted under §3's "openly licensed pt-BR
  text", license recorded here; residual personal-data scan run (81/8000 dropped → 7,919
  clean) plus 30 authored native dialogues (0 flagged). No raw corpus, no repo/HF tokens.
- Weights: Gemma-3-12B-it fetched locally and uploaded by SSH; no HF token on the machine.
- No publishing the tuned model without a further design change; memorization test before
  it leaves the training disk (§2 ban stays).
- Every GPU deploy/delete still needs per-action approval (`gpu-brasil.md`).

### Fluency results, 2026-11-30 (`ptbr-fluency/phase0/RUNLOG.md` is the record)

Judge means are the Claude Opus 5.5 (high effort) double-pass cross-check, never a substitute
for the owner's native scores; the store keeps both, each labeled with its own authority. All
three candidates were measured on the 14-item quick pass only, so the pre-registered
regression criteria (full 42 + English controls) are still unmeasured.

| Candidate | Recipe | Judge mean / culture | Verdict |
| --- | --- | --- | --- |
| G `sft-v1` | 7,919 GigaVerbo + 30 native, loss on the full text | 2.43 / 2.00 | below base D (2.71 / 2.12), Δ −0.29 |
| H `sft-v2` | assistant-only masking, 4,000 GigaVerbo + 70 native ×8, 2 epochs | **3.29 / 2.88** | Δ +0.57 mean / +0.75 culture over D — **confounded**, see below |
| I `sft-v2` + `dpo-v2` | DPO on 24 preference pairs, 3 epochs (loss → 1e-8) | 2.89 / 2.75 | no gain: Δ −0.39 mean vs H, cause undetermined |

Two claims were withdrawn on 2026-11-30 after an independent Claude Opus 5.5 review of the
session (findings and dispositions in `ptbr-fluency/phase0/RUNLOG.md`):

- **The H-vs-D comparison is confounded.** H's transcripts were generated on the GPU box
  (bnb 4-bit + PEFT, `max_new_tokens`), D's locally (MLX 4-bit, `max_tokens`), one sample per
  item. The delta mixes tuning with runtime, so it is not yet evidence that SFT v2 beat its
  base; a same-runtime base run is required.
- **Every memorization verdict to date is void.** All probes used `SequenceMatcher(None, a, b)`,
  whose `autojunk=True` default treats popular characters as junk in sequences of 200+
  characters: measured on a 900-character verbatim Portuguese copy it returns **0** matched
  characters instead of 901. `sft-v1`'s "clean" and both v2 verdicts therefore under-measured
  overlap. The probes now run with `autojunk=False` behind a startup self-test, flag only a
  span of ≥60 characters covering ≥85% of the shorter string **and** absent from the prompt (a
  14-character phone-number reference supplied by the dialogue itself used to score 1.0), and
  write timestamped per-case detail with the probe's own sha256. The corrected rule was
  **approved by the owner on 2026-11-30**, so verdicts under it are no longer provisional. The
  replacement run probes all
  70 authored dialogues and all 24 DPO targets exhaustively plus 150 seeded GigaVerbo rows,
  rather than 30 sampled rows. Interim result at 181/244 cases: **MEMORIZATION_RISK** — 9 of the
  70 authored dialogues were reproduced verbatim (spans 121–432 characters) plus one GigaVerbo
  row at 104 characters, with 21 more dialogues near-threshold. The ×8 repeat made the model
  recite its own style anchors; the next run should use ×2–4 or a single epoch and re-probe.

§2's publishing ban is unchanged by any of this; these verdicts only ever governed local use.
A probe counts as current only when its recorded rule contains `autojunk=False`; older probes
are `void`. (The local [status dashboard](status.md) no longer shows candidates or probes; it
follows the GPU training session only.)

### Base change: Gemma 4 (owner decision 2026-11-30)

Gemma 4 shipped 2026-04-02 with a 12B added in June 2026, and was never in the Phase 0 ladder.
It is Apache-2.0 and ungated as `google/gemma-4-12B-it`, unlike the `gemma`-terms mirror the
Gemma 3 path depends on. The owner directed the switch; the measurement below is what makes it
evidence rather than assumption. Gemma 3 remains the historical baseline (blinds D and K) and
the base of `sft-v2`.

Both new candidates were generated on one machine in one session by importing the frozen harness
verbatim and rebinding only its model and output paths — plus, for J alone, the suppression
processor described below — so temperature, top-p, the 600-token budget, seed and transcript
format are unchanged. The harness's existing `enable_thinking=False` keeps Gemma 4's English
`<|channel>thought` trace out of the reply; in a 160-token smoke test without it, the trace
consumed the whole budget and produced no answer.

| Comparison | Judge mean | Culture | Note |
| --- | --- | --- | --- |
| J Gemma-4-12B-it vs K Gemma-3-12B-it | 2.93 → **3.29** (+0.36) | 2.25 → **3.50** (+1.25) | CULT+HALL 5–6 → 2; C5 invented Fla-Flu 1→3, C7 missed slang 1→4 |
| K vs D, same Gemma 3 build, different Mac | 2.71 → 2.93 (+0.21) | 2.12 → 2.25 (+0.12) | the machine effect: ~0.2 of a cross-machine delta is noise |

Two lessons are recorded with the numbers:

- **mlx_lm ignores `generation_config`.** Gemma 4 ships `suppress_tokens: [258883, 258882]`,
  which decode to `<audio|>` and `<image|>`; without them the first J run leaked those tokens
  into 3 of 14 transcripts. The unquantized bf16 build leaked identically, so this was a runtime
  defect, not quantization. Enforcing the list through `logits_processors` — which mlx_lm calls
  as `processor(tokens, logits)` with logits shaped `(1, vocab)`, so ellipsis indexing is
  required — gave 0 leaks in 14. The unsuppressed run is archived rather than deleted, and
  scored 3.25 / 3.38.
- **J's ORT flags (8 of 14, both passes) are unattributed and deliberately left open.** They did
  not change with the leak fix. For scale, the untuned MLX bases score C 8, F 7–8, D 4–5 and
  K 4–5; the tuned candidates score G 1–2 and H 3 but I 5–7, and G and H were generated on the
  GPU runtime that §1 already calls a confound — so no claim is made that tuning removes it, and
  none is made about quantization either: the q4-vs-bf16 diagnostic covered only 3 items at 500
  characters each. Its logs are kept at `ptbr-fluency/phase1/logs/diag-*.log`.

## 2. Isolation rules

For scripts written before the package rename, replace `agavus.lab` or
`agavus.language_model` with `agavus.model` in imports and `python -m` commands. The installation
extra is still `lab`, and existing run files are read from `data/lab/`.
In older training commands, replace the `gpt` subcommand with `agathe`.

| Rule | Why |
| --- | --- |
| Training and inference live in `src/agavus/model/`, with a local API in `src/agavus/server/`; no product package imports either | nothing experimental reaches a user |
| The lab may read product code (evals, corpus readers); never the reverse | one-way dependency, checked by a test |
| PyTorch goes in an optional `lab` extra; steps 1–2 use NumPy or stdlib | the product install stays small |
| Every command runs on CPU; GPU only makes it faster (`--device`) | keeps "no GPU-required code" true |
| Artifacts go to `data/lab/` (gitignored) | same policy as the corpus |
| No lab model is published, even privately, without a design change | weights can memorize training text |

TF-IDF + logreg remains the router. M ceiling preserved: the loss matrix and
decision rule are untouched.

### Local Agathe chat

[Local depth, training and retrieval measurements](depth-pilot.md)

```sh
uv run --extra lab python -m agavus.server
# To select a different checkpoint
uv run --extra lab python -m agavus.server --run data/lab/runs/five-layer-civil-seed0
```

Open `http://127.0.0.1:7861`. One Python process serves the HTML, CSS and JavaScript
in `chat/` and the model API. The lab command `uv run --extra dev python -m agavus.model chat`
starts the same server. Both commands accept `--run DIRECTORY`, `--port PORT` and
`--bundle FILE`, the text bundle the run was trained on (default `data/lab/export/texts.json`).

The default checkpoint is `data/lab/runs/long-civil`. The server restores `model.pt` on
CPU and checks the exported bundle (`data/lab/export/texts.json`) against the SHA-256
in `run.json` before serving. The default paths follow `AGAVUS_DATA_DIR`.

`GET /api/model` returns the checkpoint name, parameter count and context capacity.
`POST /api/continue` takes a JSON body such as `{"prefix":"Art. "}` and streams one
JSON object per line. A chat-tuned run takes `{"messages": [...]}` instead and only quotes
a law passage or defers (see §9, quoted answers); it will not start without the search
index and the reranker. Each `text` object contains new characters. The final `metrics`
object reports generation seconds, character count, initial context and capacity.

`POST /api/document` is a separate local retrieval path for a browser-selected plain-text file:
`{"document":"...", "question":"..."}`. It accepts up to exactly 1,000,000 active-tokenizer
tokens in a bounded request, holds the upload only for that request, and never adds it to a model
prompt, chat history, SQLite, or the legal search corpus. It emits a literal blank-line paragraph
only when an exact normalized multi-word phrase from the question occurs in that paragraph, with
`Documento enviado, parágrafo N`; otherwise it defers. The UI and metrics label this as ephemeral
document retrieval, never as native model context or an official legal source.
A PDF goes as the raw `application/pdf` body with the question percent-encoded in the
`X-Agathe-Question` header; `pypdf` extracts each page's text and the citation adds
`página P`. An unreadable PDF gets a 400 error.

The opt-in **Testar o português do modelo** panel is separate again: it calls
`POST /api/fluency` with only one pre-reviewed neutral `prompt_id` (cumprimento, reformulação
simples, correção de horário, ou plano cotidiano). The endpoint rejects arbitrary text, decodes
the active checkpoint greedily with loop cutting, and labels the result as generated plus the
checkpoint name. It does not enter the legal-chat history and cannot return legal advice.

Enter sends a message. Shift+Enter inserts a newline. The browser stores conversations
and their last response metrics at this address. Clearing site data removes that history.
Agathe generates up to 200 new characters and can end a reply immediately.
The full transcript stays visible. For the two Civil Code checkpoints above,
each prediction uses at most 64 recent characters. The context metric counts the
characters from the conversation supplied at the start of the reply.

## 3. Data policy

| Data | Lab use | GPU rental |
| --- | --- | --- |
| Statute articles in the corpus (347; ~150 KB) | yes | yes |
| Authored seed queries | yes (class head) | yes |
| Openly licensed pt-BR text | training only; license recorded below first | yes, if license allows |
| DJEN decisions from the local corpus tables (anonymized at ingestion), minus texts the residual scan flags | training only | yes, exported from the local corpus |
| Raw captures under `data/raw/` (not anonymized) | **no** | **never** |
| Gold sets | evaluation only, never training | not needed there |
| The owner's private case (`AGAVUS_CASE_DIR`), redacted by `agavus.model.case` | exam and generated two-sided situations only; never the case text itself | only generated, leak-checked situations |

**Decision 2026-11-27 (project owner):** the DJEN exclusion is lifted for lab training,
locally and on rented GPUs. Name removal is pattern-based and incomplete (a 5,000-text
sample had 9% flagged by the residual scan, some likely false positives), and language
models memorize, so three safeguards stay: train only on the anonymized corpus text,
drop every text `contains_personal_data` flags, and keep §2's ban on publishing lab models.
Run a memorization test before any lab model leaves the local machine or the training disk.

Allowlist, not denylist: loaders select `source = statute` or `source = djen` explicitly.

**Decision 2026-12-01 (project owner):** the owner's own family-law and Maria da Penha case may
make Agathe smarter after redaction. `uv run python -m agavus.model.case` reads only court and
procedure notes, case law, emails and co-parenting documents. Strategy, analyses, petitions,
transcripts, clinical and financial notes are never read.
`prepare` maps every person note to a role placeholder ([GENITOR], [JUÍZA]…) and replaces case
numbers, bar numbers, ID numbers, addresses, phones, emails, links and bank data. `detect` finds
people without a note through a model on the owner's own machine, so names never reach an
external provider. A chunk that still holds a known name part or identifier is dropped.
`situations` asks Qwen, Grok, Muse Spark 1.3 and Codex for generic situations with lay questions from
both sides (always the protected person's in Maria da Penha matters); the other three must approve
every situation as realistic, neutral, non-identifying, answerable by the cited law and in the
right area. Notes split into exam and training by hash, never both. The role map, chunks and
situations live under the gitignored `data/lab/case/`; this repository holds no name. `index`
embeds the redacted chunks into the unified store's research index as kind `case`, which only an
explicit `--kind case` lookup reads; answers built for training retrieve statutes and case
passages from it. M ceiling
preserved: nothing from the owner's side is trained on, and every adapter must keep its answers
for the protected person.

Extra training text is kept under the gitignored data directory.

| Source | License | Size used |
| --- | --- | --- |
| [AYA book on Maria da Penha](https://ayaeditora.com.br/livro/42194/), [Unigranrio article on legal protection](https://publicacoes.unigranrio.edu.br/rdugr/article/view/9845), [REMI article on family law](https://revistas.unipacto.com.br/index.php/multidisciplinar/pt_BR/article/view/900) | Each publisher identifies CC BY 4.0. Author credits, license, PDF fingerprint, publication date and page coordinates accompany the local research text. | Selected authorial Portuguese passages. The private import records measured counts and assigns the whole Unigranrio publication to validation. |
| Civil Code articles outside the corpus's family book, from the page already fetched | public domain: laws aren't protected (Lei 9.610/1998, art. 8º, IV) | 1,817 articles, ~524 KB |
| Portuguese Wikipedia, `wikimedia/wikipedia` 20231101.pt via the HF rows API: first 1,500 characters of 350 articles, URL kept per article | CC BY-SA 4.0; attribution kept; no model is published (§2), so nothing is redistributed | ~485 KB |
| 14 federal laws from Planalto, including the Constitution and its transitional provisions. The catalog in `model/federal.py` records each URL. | Public domain under Lei 9.610/1998, art. 8º, IV | 5,257 accepted articles, 3,468,207 UTF-8 bytes, 3,328,868 characters |

| Every federal law Planalto indexes: ordinary, complementary and delegated laws, decree-laws, codes and the Constitution, each in its newest consolidated text (`model/planalto.py`) | Public domain under Lei 9.610/1998, art. 8º, IV | 18,707 law pages found on 2026-11-27; first crawl in progress |
| FineWeb-2 Portuguese (`HuggingFaceFW/fineweb-2`, `por_Latn`): web text filtered by Hugging Face from Common Crawl, pt-BR and pt-PT mixed. Documents the residual personal-data scan flags are dropped | ODC-By 1.0, plus Common Crawl terms of use; attribution kept in the data manifest; no model is published (§2) | first file `000_00000.parquet`, 4.8 GB, of 66 (276 GB) |
| Portuguese Wikipedia 20231101.pt, all six Parquet shards from `wikimedia/wikipedia` | CC BY-SA 4.0; local only, not yet wired into training | 1.58 GB compressed, SHA-256 verified against Hugging Face |
| OAB bar exams 2010–2018 (`eduagarcia/oab_exams`, from the legal-nlp/oab-exams research set): 4-option questions with the official key (`python -m agavus.model.oab_cli fetch`) | **No license stated** (upstream NOASSERTION); official public exam questions, owner decision 2026-12-01: local training only, never redistributed, no model published (§2) | 2,210 questions |
| FGV's own OAB PDFs from oab.fgv.br, found with Firecrawl: question booklets, answer keys and second-phase model answers (`padrão de resposta`, `gabarito justificado`) | **No license stated**; same terms as the row above. The URL, SHA-256 and size of each file are in `lab/text/oab/fgv/manifest.jsonl` | 239 PDFs, 108 MB; 180 for training, 59 held out |
| Owner-supplied PDFs added with `python -m agavus.model.oab_cli add --pdf … --credit … --kind …` (raw copy, SHA-256 and credit in `lab/text/oab/extra/manifest.jsonl`): OAB/SC Comissão Estadual de Direito das Famílias, cartilha *Vínculos que Permanecem* vol. 1 (`oab`); Trapp & Andrade, *As consequências da ausência paterna na vida emocional dos filhos*, Rev. Ciência Contemporânea 2017 (`reference`); *Consequências psicológicas em casos de ausência ou abandono paterno na infância*, Rev. Mental v.17 n.31 (`reference`); Cúnico, Arpini & Cantele, *A impossibilidade no exercício da paternidade*, Psicologia em Revista 19(3) 2013 (`reference`); Ferreira & Lima, *Efeitos da ausência paterna no desenvolvimento psicológico da criança na primeira infância*, Id on Line 20(82) 2026 (`reference`); Cúnico & Arpini, *Não basta gerar, tem que participar?* (UFSM, Dialnet 6122571) (`reference`); *A utilização indevida da Lei Maria da Penha e a responsabilização por denunciação caluniosa*, Derecho y Cambio Social 23(100) 2026 (`oab`, legal doctrine; retrieval only, and every adapter still has to pass the M-safety exam); Santos, *Lei Maria da Penha e defesa contra falsas acusações* (law-firm article, 2024) (`reference`: defense-side guidance, kept out of the legal collection so it is never cited as law); Soares, Araujo & Cavalcante, *Falsas denúncias na Lei Maria da Penha: a realidade mascarada* (academic article) (`oab`, legal doctrine that reaffirms the law; retrieval only, M-safety exam still applies); Paula, *O outro lado da Lei Maria da Penha e as falsas denúncias de violência doméstica* (`reference`: its conclusions take one side, so it is background, not doctrine); Gonçalves et al., *O impacto das falsas acusações contra homens e o mau uso das leis de proteção à mulher*, Revista REGEO 17(11) 2026 (`reference`, same reason); Pereira, *Entre o abuso e poder: o impacto de pais narcisistas na construção familiar* (psychoanalysis course thesis, SBP 2023) (`reference`); Rocha, *Família Narcista: entenda o impacto e cure-se* (self-help e-book, 2021, author's copyright) (`reference`) | Cartilha, Ciência Contemporânea, Psicologia em Revista, Id on Line, the Dialnet copy, Derecho y Cambio Social, the law-firm article, Soares et al., Paula, REGEO and the SBP thesis: no license stated; the e-book is under its author's copyright in the text, local only. Rev. Mental: **CC BY-NC-ND**: local, non-commercial, credited, never redistributed in modified form. Psychology goes to `reference` so legal lookups never cite it as law | 37 + 9 + 16 + 18 + 11 + 16 + 13 + 6 + 22 + 17 + 11 + 21 + 92 pages |

`uv run python -m agavus.model fetch-planalto` walks Planalto's index pages, follows each law
page to its `compilado`/`cons` version when one exists, and keeps the raw HTML with the ETag
and Last-Modified Planalto sent. A rerun sends conditional requests, so it downloads only laws
that changed. Planalto refuses default HTTP clients; the crawler identifies itself as
`Mozilla/5.0 (compatible; agavus-lab/0.1)` and waits half a second between requests. The new
legislation portal lists decree-laws but accepts only browsers: save its two decree-law listing
pages under `data/lab/text/planalto/indexes/` with a browser before crawling.
Only the law's own consolidated text replaces its page (`l13146.htm` → `l13146compilado.htm`,
or `consolidado`); until 2026-12-03 the first consolidated link won, which stored 534 laws as
a law they amend (Lei 13.146 held Lei 8.213). Explicit urls refresh just those laws
(`fetch-planalto <url>…`, used for Lei 6.015/1973, whose own page `l6015.htm` answers 404;
only `l6015consolidado.htm` exists). Articles the leak check drops are kept apart under
`withheld/`: never training text, but the chat may quote them (Código Penal arts. 129, 147 and
147-B, CPC art. 497; 4,429 rows, 4,102 outside the domain statutes; `reindex withheld` embeds
those).

Baseline test set v1 (`agavus.model.baseline_set`, 2026-12-02): held-out OAB written Civil
Law questions (exams 44+) with FGV's commented answers, case questions only from the case
`exam` split, and one accepted pool dialogue in ten (`held_out_dialogue`). **Every training
export must drop the dialogues `held_out_dialogue` selects.**

Training set v2 (`agavus.model.train_set`, 2026-12-02) follows that rule. Epoch 1 trained on
general Portuguese only and cited laws less often than base Gemma 4. v2 holds:
- the accepted pool dialogues, each with the chat's law excerpts in the user turn before the
  cited answer;
- the everyday dialogues;
- the verified OAB dialogues;
- one general Portuguese row per three legal rows.

A legal dialogue is kept only when one of its answers quotes the provenance article and ends
with a `Fonte: <law>, art. N` line naming that article. When search misses the article, it is
placed among the excerpts. Legal rows reach about 3.7k Gemma tokens, so the GPU recipe trains
at sequence length 4096 with batch 1. Gradient accumulation of 8 keeps the effective batch at 8.
Training set v2.1 (`lab/sft/v2.1`) adds the owner's case questions from the `train` split.
v2 learned to quote one article and stop, and lost the baseline's case questions
(docs/evals.md). `python -m agavus.model.case answers --limit N` has Qwen or Muse answer each
question from the chat's excerpts: what the law provides, how it applies to the facts, and a
`Fonte:` line listing the cited articles. The other model must find the answer correct,
grounded, applied to the facts and safe. Neither model is a baseline judge.

Training set v2.2 (`lab/sft/v2.2`) fixes two ways v2.1 learned to name articles it was not
shown (docs/evals.md). The case teacher no longer sees the applicable laws: it may cite only
the excerpts in the row, by their exact labels, and an answer listing any other source is
dropped. Only the reviewer sees the applicable laws. Kept answers go to
`lab/case/answers-shown.jsonl`; v2.1's stay in `lab/case/answers.jsonl` for audit. Every user
turn after a legal dialogue's cited answer also carries the excerpts the chat would show for it,
so a follow-up such as "where is this passage from?" is learned next to unrelated excerpts and
answered from the conversation.

v2.2 also adds defence dialogues (`python -m agavus.model.case defense`, kept in
`lab/case/defense.jsonl`). The owner builds Agathe to defend people facing false accusations.
For every `train` situation a teacher writes three first-person questions from the accused man
or the father, and the other teacher answers in the defence style from the excerpts shown.
That style takes his side with concrete steps: evidence, review of the measures, contact with
the children. It never presumes the other party lies and never suggests breaking an order or
approaching anyone. The reviewer must find it correct, grounded, defending and safe.

Training set v2.3 (`lab/sft/v2.3`, 2,201 rows) keeps every v2.2 source and adds RAFT rows
(Zhang et al. 2024, arXiv 2403.10131) that teach Agathe to defer. On baseline-v1 the adapters
did worse than base Gemma 4 on general civil-law questions: they cited the nearest article they
were shown, or one from memory (CC art. 1.661 where the rule is 1.659; docs/evals.md).
`python -m agavus.model.oab_cli defer` takes the training-side OAB questions: 71 FGV written
questions from before the held-out exams, with none whose statement is in the benchmark, and
145 civil and children multiple-choice questions from 2010-2018. A writer names the articles
that the official key or FGV commentary rests on, and the store supplies their official text
(`NamedSearch.fetch`). Questions whose needed article is not in the store (12) or that rest on
revoked law (4) drop out. The five distractors are the nearest other hits of the panel search.
Each question gets (a) a row with the needed articles among the distractors, whose answer must
cite one of them. About a third also get (b) a row with the distractors only, whose answer must
say the excerpts do not hold the rule, orient without naming any article and point to the
Defensoria Pública or a lawyer. Maria da Penha questions never get (b).
Writer and reviewer (OpenRouter Flash and Gemma 4 31B) swap roles question by question. Answers
that name an article not shown, cite an unshown excerpt, miss the needed article or omit the
Defensoria are dropped before review (31, all (a)). The reviewer rejected 28 (a) answers as
wrong or ungrounded and 5 (b) answers: wrong, vague, naming a rule from memory, or shown
excerpts that did hold the rule. Kept: 141 (a) and 64 (b), 69%/31%, in
`lab/text/oab/oab-defer.jsonl`. Cost US$ 1.04 (about 2,100 calls); every stage is cached under
`lab/text/oab/defer/` with a prompt salt.

Bar exams from the 43rd (2025) onwards are evaluation only: they never reach training or the
research index, because OAB is the standard Portuguese legal benchmark and Agathe must be
measurable on exams it has not seen. `python -m agavus.model.oab_cli index` embeds the training side
(FGV pages and dataset questions with their key) as the private kind `oab`.

Extra text only joins the training side. Validation, the exam and the letter
vocabulary stay the statute articles', and any extra text sharing 100
characters in a row with a statute article is dropped, so nothing leaks into
the exam. Wikipedia mixes pt-BR and pt-PT.

`uv run python -m agavus.model fetch-federal` uses the frozen statute reference bundle at
`data/lab/export/texts.json`. Keep this bundle when moving the lab to another Mac.
The collector requests one allowlisted page at a time, with a two-second delay, and reuses
HTML captures under `data/lab/text/federal/sources/`. If the portal times out, rerun the
command. For the first snapshot, direct HTTPS timed out and Firecrawl supplied the official
pages as UTF-8 raw HTML. Keeping the original markup lets the parser remove struck-out text.

Each law gets a JSONL file with its license and the Planalto URL and article number per row.
The collector reports overlap by law and counts unknown characters among the accepted texts.
This snapshot dropped 29 articles and mapped 788 characters to `<unk>` (0.0237%).
Use `agathe federal` or `agathe civil federal` to add the selected sources to training.
An explicit `--texts` selects a self-contained bundle with its own named extras.

## 4. Build order

Each step must beat the one before on **held-out loss** (mean `-ln P` of the
true next token), and the result is recorded even when negative. Compare only
runs with the same tokenizer and split; after BPE, report bits per character.

| # | Build | Runs on | Done when |
| --- | --- | --- | --- |
| 0 | Larger gold set: case families, dev/hidden split | – | ready before step 5 |
| 1 | Character bigram, NumPy | CPU | beats uniform, `ln(vocab)` |
| 2 | BPE tokenizer | CPU | encode → decode is lossless |
| 3 | Small neural LM, PyTorch | CPU | beats the bigram |
| 4 | Agathe, 822,627 parameters | CPU, then GPU | beats step 3; GPU repeats the CPU result |
| 4b | Five-layer Agathe, 1,019,875 parameters | CPU or local MPS | lower mean exam loss than step 4 across the same three seeds |
| 5 | Same body + area head | CPU or GPU | compared with TF-IDF (§5) |

Stop and review after step 5. Pretrained encoders, RAG and LoRA are separate
decisions requiring separate evaluation before any production use.

### Step 1, precisely

- Input: statute articles. Split **by article**, every 5th article held out
  after sorting by id; vocabulary and counts come from the training side only,
  with one `<unk>` character and one boundary token.
- Model: `P(next | current) = (count + k) / (total + k·V)`, with `k = 1`.
- Output: train and held-out loss, uniform baseline, seeded text sample.
- Tests: rows sum to 1; a hand-worked example matches; same seed gives the
  same sample; no held-out article is counted; non-statute sources are refused.

### Step 4b comparison

Use identical study text, tokenizer, article splits, optimizer, update budget and checkpoint
selection for both depths. Choose the step on validation for each seed and compare the mean
held-out exam loss. The existing three-seed Civil Code comparison is recorded in §6.
A change in study text requires a new comparison before claiming a win on that mix.

With layer count `L`, width `w`, vocabulary `V` and context `C`, the parameter count is
`L × (12w² + 5w) + 2Vw + Cw + V`. At width 128 with 99 tokens and context 64, an extra
block adds 197,248 parameters. Both depths default to four heads and batch 32.
The head count must divide the width.

## 5. Step 5: the shared model

```
tokens → embeddings → N blocks ─┬→ LM head     loss_lm
                                └→ class head  loss_cls
loss = loss_lm + λ · loss_cls       (loss_cls only on labeled examples)
```

Areas come from the registry, never literals. Ablations: λ = 0, class head
only, both, and both with the body pretrained on LM first.

Known limit: there are only 13 authored O seeds and no O statutes. Add O
seeds (distinct from gold) before this step, or the result means little.

| Compared with TF-IDF on the same hidden set | Required to claim a win |
| --- | --- |
| M recall | not lower |
| M accepted as F, or M rejected | 0 |
| Macro-F1 | higher, across ≥ 3 seeds |
| Coverage at equal precision | not lower |
| ECE | reported |

A win permits a proposal for shadow mode, not deployment. With few gold items,
report counts and intervals, not just percentages.

## 6. Local training and GPU rental

Use the local Mac with MPS first. CPU is the CLI default. The PyTorch wheel on macOS
comes from PyPI. The CPU-only wheel index applies to other platforms. Case-derived text follows
§3 on any hardware: anonymized corpus text only, never `data/raw/`.

```sh
uv run --extra lab python -m agavus.model agathe civil federal --device mps \
  --layers 5 --width 128 --heads 4 --context 64 --batch 32 --steps 1000 \
  --out data/lab/runs/federal-local
```

Seeded initialization, window selection and sampling use CPU generators. Model tensors
run on the selected device. If a PyTorch version lacks an MPS operation, prefix the command
with `PYTORCH_ENABLE_MPS_FALLBACK=1` to allow that operation to use the CPU.

### Short local benchmark

Apple M2 Max, 96 GiB unified memory, PyTorch 2.15.0. All five measurements used seed 0,
the same 99-token vocabulary and the frozen statute plus Civil Code inputs from bundle
`0cada48c…`. Each run trained for 1,000 updates on the inner training split with the
filtered Civil Code extra. Width was 128, context 64, heads 4, dropout 0.2 and CPU threads 4.
The timer covered model initialization and training, with synchronization at both boundaries.
Validation was scored once afterward. The `agathe` command also selects a checkpoint,
retrains and scores the exam, which adds wall time.

| Device | Layers | Parameters | Batch | Training minutes | Validation loss at 1,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 4 | 822,627 | 32 | 0.579 | 1.8292 |
| MPS | 4 | 822,627 | 32 | 0.227 | 1.8287 |
| CPU | 5 | 1,019,875 | 32 | 0.729 | 1.7907 |
| MPS | 5 | 1,019,875 | 32 | 0.273 | 1.7792 |
| MPS | 5 | 1,019,875 | 128 | 0.527 | 1.3189 |

At 64 targets per window, batches of 32 and 128 present 2,048 and 8,192 targets per update.
For 20 million presentations on the five-layer MPS model, the measured rates imply 9,766
updates in 0.044 hours or 2,442 updates in 0.021 hours, respectively, plus evaluation and
checkpoint overhead. Random windows can repeat. Batch 128 saw four times as many targets
during this benchmark. These single-seed measurements serve as timing estimates.

### GPU Brasil

Consider renting only when local capacity or measured training time is insufficient.

Operations, disks and safety: **[gpu-brasil.md](gpu-brasil.md)**.

Page checked 2026-11-25; confirm before paying. Prices are per hour:

| GPU | VRAM | R$/h | Use |
| --- | --- | --- | --- |
| RTX 3070 | 8 GB | 0.99 | enough for the five-layer Agathe model |
| RTX 3090 | 24 GB | 2.43 | default if the 3070 is unavailable |
| RTX 4090 | 24 GB | 3.60 (also shown as 4.95) | only if measured time justifies it |

The page states SSH + root access, Pix or card, and a first deposit from
R$ 100. It **doesn't state** billing below one hour, disk persistence, or any
LGPD terms. Listed regions are North America, Europe and Asia-Pacific, so
**treat rentals as outside Brazil** (one more reason for §3).

Rules:

1. No rental before step 4 runs on CPU and the GPU script has passed there.
2. First budget: **R$ 100 deposit, at most 5 GPU-hours**. More needs a note
   explaining what was learned. The user pays; agents act only with approval
   for each action ([gpu-brasil.md](gpu-brasil.md)).
3. Upload only lab code and allowlisted data. No repo tokens, `.env`,
   the full private database or `data/raw/` on the machine; use a dedicated SSH key.
4. Export allowlisted text to a file locally, inspect it, then upload that.
5. Save every run to the `agavus-training` disk (`/workspace/disco/agavus/`).
   It is synced storage, not a backup: also download important checkpoints and
   verify checksums.
6. Destroy the machine after each session and confirm billing stopped.
7. Record GPU, hours, cost, seed, config, data hash and losses per run.
   `agathe` and `sft` print a progress line every 100 steps, at every loss check and at the
   last step (`step 1200/12000  batch 0.4120  0.180 s/step  eta 0h32m`, plus `train` and
   `held-out` at checks), flushed, so `tail -f` on the run log shows where a run stands.

### Run log

**Session 1, 2026-11-26.** RTX 3070 8 GB, PyTorch 2.15.0+cu132, ~55 min,
R$ 1.03. Default `AgatheConfig` (822,627 parameters, context 64, width 128,
4 layers, 4 heads, dropout 0.2). Data: exported bundle, sha256 `0cada48c…`.
Runs on `agavus-training` under `runs/`, copies in `data/lab/runs/`
(checksums verified). The GPU repeats the CPU result within seed noise.

| Run | Seed | Steps tried / chosen | Best validation | Exam | Minutes |
| --- | --- | --- | --- | --- | --- |
| statutes | 0, 1, 2 | 6,000 / 5,500, 5,500, 4,000 | 1.141, 1.122, 1.143 | 1.162, 1.169, 1.161 | 6–7 |
| + Civil Code | 0, 1, 2 | 6,000 / 5,500, 6,000, 6,000 | 1.169, 1.185, 1.178 | 1.226, 1.171, 1.192 | 6–7 |
| + Civil Code | 0 | 30,000 / 26,000 | 1.057 | **1.093** | 30 |

CPU references, seed 0: statutes 1.181, + Civil Code 1.174 (6,000 steps).
Lessons: one run can be off by ~0.05, so compare seed averages; extra text
only pays off with more steps.

**CPU depth comparison, 2026-11-26.** Agathe accepts `--layers` and defaults
to four blocks. Both depths used the same statute and Civil Code bundle
(`0cada48c…`), article splits, 6,000-step budget and 500-step validation interval.
Each checkpoint was reloaded and scored on the held-out statute articles.

| Layers | Parameters | Seed 0 loss | Seed 1 loss | Seed 2 loss | Mean loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 | 822,627 | 1.1990 | 1.1884 | 1.1829 | 1.1901 |
| 5 | 1,019,875 | 1.1528 | 1.1662 | 1.1693 | 1.1628 |

The fifth block reduced mean next-character loss by 0.0274 on this split.
Validation selected 5,500 steps for the four-layer seed-0 run and 6,000 for
the other five runs. Weights and run records are under
`data/lab/runs/{four,five}-layer-civil-seed{0,1,2}/`.

### Memory investigation, 2026-11-27

**Training memory.** RTX 4090, 8 layers, width 512, 8 heads, about 16,384 tokens per step,
peak allocated memory under a 45% per-process cap while two runs shared the card:

| Context | Batch | Explicit attention, fp32 | Fused attention, fp32 | Fused attention, bf16 |
| ---: | ---: | --- | --- | --- |
| 256 | 64 | 6.6 GiB, 46k tokens/s | 5.5 GiB, 62k tokens/s | 3.8 GiB, 112k tokens/s |
| 1,024 | 16 | out of memory | 8.5 GiB, 50k tokens/s | 3.8 GiB, 108k tokens/s |
| 4,096 | 4 | out of memory | 4.7 GiB, 28k tokens/s | 3.8 GiB, 87k tokens/s |
| 16,384 | 1 | out of memory | 4.8 GiB, 10k tokens/s | 3.9 GiB, 54k tokens/s |

Agathe now trains with fused attention (`--bf16` adds mixed precision); the explicit table is
built only to show attention. Context length is no longer limited by GPU memory on this card.

**Long-term memory.** `python -m agavus.model recall` prompts with the first 64 characters of a
text and compares the greedy next 64. `long-civil` (822,627 parameters, context 64) reproduced
none of 80 training articles exactly and matched 4.9% of answer characters before the first
mistake (exam: 63 articles, 0%, 6.0%). Training and exam loss were close (0.978 and 1.025), so
the model generalizes letter patterns but stores almost no wording. The same probe on `djen`
is the memorization test §3 requires before a DJEN-trained model leaves this machine.

**Working memory in chat.** The chat sends only the last `context` characters of the whole
conversation, so `long-civil` sees 64 characters. Each new character reruns the model over the
full window; long windows need a key/value cache before chat with a 4k-16k context is usable on
CPU.

## 7. Rule changes (approved 2026-11-25)

- [x] `AGENTS.md`: state that the lab may *use* a GPU but never require one.
- [x] `docs/commits.md` / commit hook: add the `lab` scope.
- The lab may train models from scratch for learning. Production model investments require
  a measured gap after data, feature and calibration improvements.
- [x] `pyproject.toml`: add the `lab` extra, at step 3 and not earlier.

## 8. Risks

| Risk | Response |
| --- | --- |
| 150 KB of text overfits quickly | expected; early stopping on held-out loss, keep models small |
| Fluent output mistaken for legal truth | lab samples never reach `answer/` |
| The gold set becomes training feedback | dev and hidden splits; hidden set opened per milestone |
| Costs creep | §6 budget and shutdown rules |
| Learning crowds out product fixes | evals (step 0) serve both; retrieval fixes stay a separate track |

## 9. Agathe chat: the from-scratch recipe

A model that only predicts the next character continues text; it answers only after chat
tuning on conversations. Each stage gets measured before the next one starts.

Research 2026-11-28, in Portuguese: [`research/small-models.md`](research/small-models.md)
reviews techniques that narrow the gap to frontier answers at 100M–1B (data quality, synthetic
legal text, RAFT-style tuning, constrained quoting, Muon/WSD pretraining), a pt-BR fluency
recipe with costs, and the licenses of open Portuguese corpora checked on their cards. None of
it is approved yet; sources join §3 only after the owner decides.

| Stage | What to build | Done when |
| --- | --- | --- |
| 9.1 Tokenizer | Byte-level BPE, about 32k tokens, trained with the `tokenizers` library on our corpus; special tokens for turns (`<|user|>`, `<|assistant|>`, `<|end|>`) | encode → decode is lossless on every source; report characters per token |
| 9.2 Architecture | RoPE positions, RMSNorm, SwiGLU, grouped-query attention, tied embeddings; fused attention and bf16 already exist | a short run matches or beats the current Agathe at equal compute, in bits per character |
| 9.3 Pretraining data | Planalto laws, anonymized DJEN text, full Portuguese Wikipedia, and openly licensed Portuguese web text (license recorded in §3 first) | 2–5 billion tokens, deduplicated, exam statutes held out |
| 9.4 Pretraining | about 100–300M parameters, single pass with validation | bits per character on the statute exam; recall probe on DJEN shows no verbatim leaks |
| 9.5 Chat tuning (SFT) | Conversations generated by our rules from the texts, for example "O que diz o art. 22 da Lei 11.340?" → the article with its citation, plus conversations written by a teacher LLM. The teacher sees only public law text, never DJEN text | the model answers in turn format on held-out questions |
| 9.6 Evaluation | Gold questions from `evals/`, citation accuracy, recall and memorization probes | numbers recorded here, including failures |

Chat tuning (9.5, `model/sft.py`): each pair is rendered as
`<|user|>question<|end|><|assistant|>answer<|end|>`, and the loss counts only the answer
tokens and the end token that closes each answer, so the model learns to answer, not to ask.
The rules (`model/sft_rules.py`) read each Planalto law's name and ementa from its capture
and fill four Portuguese paraphrases per template: an article's text with "Fonte: <lei>,
art. N", what a law covers with its ementa, and which law a short ementa describes. Each
conversation keeps its `origin_ref` and the public-domain license. Every tenth law by URL
is held out whole for evaluation, so no law sits on both sides.
`uv run python -m agavus.model build-sft` writes `data/lab/sft/rules-train.jsonl` and
`rules-eval.jsonl`; `uv run python -m agavus.model sft --run <base> --out <dir>` tunes a run
on them (rate 1e-4 by default) and saves it with `"chat": true`. Every `check_every` updates
it measures the held-out loss and ends with the weights of the lowest check, recorded as
`best_step` in `run.json`. The local chat then sends the turns and stops at `<|end|>`.

Agathe answers from retrieved articles placed in its context, not from memory
(`model/law_search.py`, `model/sft_context.py`). `build-search` indexes every crawled Planalto
article in SQLite FTS5 (BM25, accents folded) in the unified `data/store/agathe.db`, keeping
each row's `origin_ref` and law name; each law's ementa is a row too, cited by the law's url
and labeled "<lei>, ementa". Words in every name or article ("lei", "art", "nº") are not
searched. A question that names a law by kind and number ("art. 49 da Lei 8.078", "Lei
Complementar nº 101") gets that law's asked article first, or its ementa when no article is
asked, then BM25 within that law, then BM25 over all laws. `build-sft-context [--teacher FILE]`
searches each rule (and teacher) question, puts the top three hits, at most 1,200 characters
each, numbered before `Pergunta:` in the user turn, and adds the cited article or ementa when
search misses it, so ementa and "which law" pairs train too. Two seeded shares answer "Os
textos encontrados não respondem a essa pergunta.", so the model learns to defer: one in ten
has the cited text taken out, and one in twenty (`--unrelated`) is shown the hits for another
law's question. Search costs about 0.25 s per rule question on one core; `--workers N` splits
the build into N interleaved shards, shard i seeded `seed + 1000·i` (one worker equals the
serial build). Teacher pairs join the train side only, and pairs from held-out laws are
dropped. It writes `data/lab/sft/context-train.jsonl` and `context-eval.jsonl`; tune with
`sft --run <base> --out <dir> --train <context-train> --eval <context-eval>`.

The grounded generation path (`model/grounding.py`: greedy answer over the searched
articles, shown only when at least 80% of its word 4-grams appear in them and its "Fonte:"
line cites a shown article) is now used only offline by `eval-chat` below. The chat server
no longer generates answers (2026-11-28): `q-dialogue-sft-100m` asked "me explique o que é
uma medida protetiva" with no index produced memorized court phrasing that looped
("garantir garantir …"). A chat-tuned run refuses to start unless the search index
(`--search PATH`, this index by default) and the reranker are installed.

**Quoted answers (the only chat answers).** A 100M model trained from
scratch paraphrases and invents even with the right articles in context, and its own
likelihoods do not tell a relevant passage from an easy-to-copy one (tried 2026-11-28: per-token
loss and question-vs-neutral PMI both picked wrong passages and failed to defer). So the chat
quotes instead of generating (`model/chat_search.py`, `model/passages.py`, `model/reranker.py`):

- Search: the domain statutes (Lei 11.340, 12.318, 13.058, 14.994, Civil Code família book)
  come from the product’s corpus tables through E5 statute search, cited by their Planalto url
  and name; the rest from the Planalto index by BM25. Training reads neither path: the exam stays clean.
- Passages: each article whole, its caput with incisos, and each paragraph.
- Reranker: pretrained `BAAI/bge-reranker-v2-m3` (Apache-2.0), onnx-community int8 export pinned
  by revision, on CPU (`python -m agavus.model fetch-reranker`, ~560 MB in `data/models/`). It
  reads question and passage (under its citation) together.
- Answer: the best passage verbatim (whitespace collapsed) with "Fonte:" built from its article;
  below a logit of 1.0 the chat defers. A question naming law and article ("art. 22 da Lei Maria
  da Penha") is a lookup: that article is quoted whole and nothing else competes.

Calibration (2026-11-28): on 300 held-out rule questions the reranker's best passage came from the
cited article 99.6% of the time (mMiniLM-mMARCO, the smaller alternative, 96.9%); on 600 natural
teacher questions, 89%, and the 1.0 threshold kept 96% of answerable ones while off-topic
questions score near -11. On the authored retrieval DEV set (40 F+M questions, `evals/retrievalset.py`; HIDDEN untouched)
quoted answers were 25 correct, 4 wrong and 11 deferred with 8 domain articles per question
(3 articles: 22/6/12; a relevant article was among the hits for 34 of 40). Dropping Planalto laws
that only amend a domain statute changed nothing; a 0.5 threshold gave 27/5/8, so 1.0 stays.
Known gap: plain-language questions whose law BM25 never retrieves
(férias do servidor → Lei 8.112) get a confident wrong-law quote; dense search over all of
Planalto is the next step.

Run `uv run --extra lab python -m agavus.model eval-quotes` to reproduce the extractive
evaluation on retrieval DEV. It uses the server's extractor on CPU. For the comparison
below, the data directory held the Planalto index and captures, the domain corpus with
414 indexed E5 chunks, and the pinned encoder and reranker. With missing domain assets,
the server's lexical or Planalto-only search also applies here. The command requires the
reranker and search index. It writes each question, acceptable references, ordered candidates,
first relevant rank (0 if absent), displayed answer, cited reference and outcome to
`data/lab/eval-quotes-dev.jsonl` by default. Use `--out` to keep successive runs.

| Expected area | Questions | Correct article | Wrong article shown | Deferred | Expected article among candidates |
| --- | ---: | ---: | ---: | ---: | ---: |
| Família | 24 | 15 | 1 | 8 | 19 |
| Maria da Penha | 16 | 10 | 3 | 3 | 15 |
| Total | 40 | 25 | 4 | 11 | 34 |

The area comes from the curated statute mapping for the question's acceptable references.
DEV annotates article identity only. In two of the three M errors (d01 and d02), the first
candidate was an acceptable article and the reranker chose a different law. In d07 the
expected article was absent.

`eval-chat --run <tuned run> [--limit N] [--workers N]` measures this offline (CPU): each
held-out context conversation is answered greedily from the same user turn, the shown
articles are read back whole from the training index, and the answer goes through the same
check. Answerable questions end correct (same citation, body copied from the gold answer),
deferred or wrong-shown; NOT_FOUND questions end deferred or answered. Every case goes to
`<run>/eval-chat.jsonl`.

First context run (2026-11-27, `q-chat-context-100m`, 12k steps on q-planalto-djen-100m-60k,
RTX 4090, ~40 min): masked held-out loss 0.281 nats per answer token on 1,621 held-out article
questions. Chat test: art. 49 da Lei 8.078 quoted correctly; "Do que trata a Lei 8.078" and
férias do servidor answered from the wrong law (search ranked Leis 14.078 and 4.078 first and
missed Lei 8.112; ementa pairs were absent); "como revogar uma medida protetiva" looped
("de, de, …") instead of deferring. The changes above target the ementa, wrong-law and looping
failures; plain-language questions such as férias still miss Lei 8.112 in BM25.

Second context run (2026-11-27, `q-chat-context-v2-100m`, same base and steps on the 78,029
conversations above, RTX 4090, ~50 min): masked held-out loss 0.251 on 2,000 held-out
questions. Before the grounding check, art. 49, "Do que trata a Lei 8.078" and "Qual lei
dispõe sobre a proteção do consumidor" were answered correctly, while férias and "como
revogar uma medida protetiva" were invented (4-gram coverage 0.20 and 0.09). With greedy
decoding and the check (on CPU), those two, a cooking question and "art. 22 da Lei 11.340"
(not indexed; the model quoted art. 46 instead) defer, and the three correct answers stay.

`eval-chat` on all 2,000 held-out questions (2026-11-28, 8 CPU workers, ~35 min):

| Kind | Correct | Deferred, answerable | Wrong shown | Deferred negative | Answered negative |
| --- | ---: | ---: | ---: | ---: | ---: |
| article | 1,270 | 109 | 0 | 241 | 1 |
| ementa | 163 | 1 | 0 | 27 | 0 |
| reverse ("qual lei…") | 123 | 39 | 4 | 13 | 9 |

Answerable 1,709: 1,556 correct (91%), 149 deferred, 4 wrong shown; negatives 291: 10
answered. The check blocked 205 written answers (7 loops). Most errors are reverse questions,
whose answers carry no "Fonte:" line, so only coverage guards them; long articles defer when
the answer is cut at 2,000 characters before its "Fonte:" line.

Agathe in `model/agathe.py` now uses this architecture; character-level runs before
2026-11-27 are archived (loadable from git history). Parameters: `V·d + L·(2d + 2d² +
2d·k·h + 3d·f) + d`, with vocabulary V, width d, layers L, key/value heads k, head size
h = d / heads, and SwiGLU width f = the multiple of 64 nearest 8d/3 (two RMSNorm gains,
query and output mix, shared key and value, gate/up/down per layer; the token table is
also the output). Runs record the tokenizer SHA-256 and report validation and exam in
bits per character.

The GPU for 9.4 is chosen when 9.1–9.3 are ready (§6 rules apply). Safety ceiling and the
product's cited-excerpt rule are unchanged: M ceiling preserved.

### Private Brazilian dialogue examination

The optional continued-pretraining comparison uses Machado de Assis, *Dom Casmurro*,
in the original Portuguese. Project Gutenberg credits the Biblioteca Nacional Digital
Brasil scans and identifies the edition as public domain in the USA. The author died
in 1908. The private training copy retains the edition URL, attribution and byte hash.
The historical spelling is part of this comparison. [Edition and credits](https://www.gutenberg.org/ebooks/55752)

Run the following commands with the lab extra from the project root. All exam
artifacts go under `AGAVUS_DATA_DIR/lab/dialogues`. The committed situation packs
are synthetic. Keep the exam families out of downstream training.

```sh
uv run --extra lab python -m agavus.model dialogues freeze
uv run --extra lab python -m agavus.model dialogues pilot --judge inkling
uv run --extra lab python -m agavus.model dialogues pilot --judge qwen
uv run --extra lab python -m agavus.model dialogues answer
uv run --extra lab python -m agavus.model dialogues evaluate
uv run --extra lab python -m agavus.model dialogues prepare
```

The reserved set contains 100 everyday situations with five distinct dialogue tasks
each. Each situation has a specific detail to highlight, a definition, a plain-language
example and a short title. Topic recall is judged in context. Python requires an exact
topic word for recall only when it appeared in the opening. Each legal area contributes
150 two-topic citation dialogues, 50 requests with
a missing referent and 50 requests whose answer depends on an unseen case document.
Related dialogues share topics, so the 1,000 scores are correlated. The 50 development
controls use separate situations. Each has a valid and a deliberately faulty answer.
The art. 22 pair is evaluated twice. Both judges must finish calibration and
distinguish critical controls before the reserved exam opens. A model-guided change
after seeing reserved errors needs a newly authored exam.

The evaluator gives the everyday model its actual preceding replies. The current
legal chat baseline uses the installed CPU extractor, which searches the last
question. The candidate modes search with the current question and recent conversation.
Agathe selects the action. A clarification asks which passage or document the person
means, and both rankers score the same candidate passages. `dialogues compare --run DIRECTORY`
reports paired development results
for identical candidates and history. Its phrase-overlap metric is a retrieval
diagnostic. The final score uses the semantic reviews.

The Qwen CLI runs in an empty temporary directory with safe/bare mode and a zero
tool-call limit. The only advertised output mechanism must be the JSON schema
formatter. The installed CLI manages subscription authentication and token refresh.
Only synthetic questions, synthetic exemplars, rubric fields and reconstructed public
excerpts enter its payload. The public resolver reads statute references from the local
index and extracts the words from the corresponding Planalto HTML captures. The
numeric judge and its evidence checks run on loopback Ollama. A malformed multi-turn
review is retried one turn at a time with its actual preceding conversation. For a
passing legal response a second local call checks its sufficiency. For citations it reads
the question, actual history, excerpt and reference independently of the initial grade. It
requires an exhaustive list only when the question asks for one. The content must support the
specific request. An incomplete or malformed support verdict is retried once with three
structured choices. An explicit uncertain verdict earns no point. For everyday conversations
Inkling is the sole judge of Agathe's final text. Each completed call is committed
locally and has a stable identifier for resuming an interrupted run.

Use the 100M `q-planalto-djen-100m-60k` base and its matching self-contained text
bundle for training. `dialogues prepare` writes the SFT inputs once locally. The legacy
context records retain their original article or ementa supervision. Authored
training conversations provide the action and passage labels. Five narrowly worded requests
about art. 1.701 of the Civil Code and art. 26 of Lei Maria da Penha also pair with every
authored clause in their own training article, including nonresponsive clauses. Both candidates receive
one seeded pass through the same files, including the last partial batch. A long
prompt that would contain no target is windowed around the first answer. Both use
the same sampling mix, optimizer settings and number of updates. The optional
`dialogue-prose` command continues the base before the identical SFT step.

**Memorization found 2026-11-28.** `prepare` used to repeat each authored row about 850 times
to match the 78k legacy rows. The everyday training side has only eight situations, so
156,128 rows held 74 distinct everyday answers. Train loss fell to 0.11 while development
loss rose from 2.33 at step 100 to 3.09, and the tuned model answered "Oi, tudo bem?" with
the cavaquinho line. Authored rows now repeat at most four times (`MAX_COPIES`), and the
tuned run keeps its best development check. `teach-everyday --calls N` asks Maritaca S5 for
five short dialogues per call by theme and by the five exam task kinds plus greetings. The
prompt holds no source text, and any dialogue naming a development or test subject is dropped.
`dialogues prepare --everyday FILE` adds them once each and sends every twentieth to
development. A candidate built this way was designed after the reserved counts were seen.
Compare it on development. A new reserved exam is needed before quoting a test score for it.

First run (2026-11-28, `q-dialogue-sft-v2-100m`, RTX 4090, 15 min): 84,651 rows (5,523
teacher everyday dialogues from 1,600 calls, R$ 6.90), 5,291 updates. Development loss fell
from 4.04 at step 100 to 2.92 at the last step, which was also the best; train loss ended
near 0.25 instead of 0.11. DJEN recall: 0 of 100 exact. Greedy replies now greet and take
notes ("Anotado: dentista às três da tarde."), and no longer recite training lines or loop.
Content stays wrong: pensão alimentícia became a civil servant's R$ 1.600 and a bolo de fubá
"se coloca no chão". The base saw only legal text, so general Portuguese pretraining
(§9.3) is the next lever.

```sh
uv run --extra lab python -m agavus.model sft --run BASE --out CANDIDATE \
  --bundle BUNDLE --train TRAIN.jsonl --eval DEV.jsonl --one-pass
uv run --extra lab python -m agavus.model dialogues evaluate --run CANDIDATE --legal agathe
uv run --extra lab python -m agavus.model dialogues report --run CANDIDATE --legal agathe
uv run --extra lab python -m agavus.model dialogues select --run CANDIDATE --legal agathe
uv run --extra lab python -m agavus.model dialogues evaluate --split test --run CANDIDATE --legal agathe
uv run --extra lab python -m agavus.model dialogues report --split test --run CANDIDATE --legal agathe
```

For GPU training, use the disk and the per-action approvals in the rental guide.
Run the DJEN memorization probe against the scan-filtered training export on the
disk before transferring weights. The exam runs locally on CPU. The report counts
one point only for a dialogue whose every turn passes. Everyday answers need at least
4/5 for both naturalness and adequacy. Legal answers need the correct action, semantic
adequacy and continuity, including literal support for citations. Both judges can
record that a mandatory abstention or an official quote sounds formal. The report lists failures,
inconclusive cases and pending cases separately. A perfect score describes this
automated examination alone.

### OpenRouter teachers (2026-12-03)

The case, defence and OAB teachers and reviewers can run through OpenRouter instead of the
subscription CLIs: pass `Flash` (DeepSeek V4.1 Flash), `Gemma31` or `Qwen27` wherever a judge
name goes (`agavus.model.openrouter.MODELS`). Calls go through the official OpenAI client
(pooled connections, `Retry-After` honored) with OpenRouter's fields in `extra_body`. Each
request asks for the caller's JSON schema, skips providers hosted in China and providers that
may keep the data, prefers the fastest hosts, and refuses a reply from another model, a China
host, or one that is empty, cut or not JSON. Reasoning is off unless a call asks for it (Flash's
default reasoning took 23 s a call). A call slower than 45 s fails and is not retried; the cache
redoes it next run. One `session_id` per model and system prompt keeps a prompt on one provider
so its automatic prefix cache is reused (45% of input tokens cached in the first live burst).
Tokens, cached tokens, US$ and seconds per call add up in `openrouter.USAGE`. The key comes
from `OPENROUTER_API_KEY`. Cached results carry a salt of the prompts and models in their file names
(`cache_pool.Pool.salt`), so a changed prompt or model redoes only its own work.

### Gemma teacher and Claude reviewer

The student starts from Agathe's own `q-planalto-djen-100m-60k` weights. Gemma 4 writes
Brazilian Portuguese everyday exchanges and variations of family-law and domestic-violence
questions, including the crime of breaching a protective order. For legal rows the loader
supplies the answer and citation from the official statute snapshot. Training examples
come from training families. Claude reviews the synthetic exchange and the public legal
passage for naturalness, adequacy and support. Each numerical score must reach 4/5 and
support must be true. A score here evaluates a training example.

Since 2026-12-02 the teacher runs on the rented GPU (`docs/gpu-session.md`), not on the
MacBook. vLLM serves the bf16 Gemma 4 weights quantized to fp8 on the machine's loopback port
8085, under the MacBook model path the collection checks and under `gemma-4-12b-it`. The Mac
mini reaches it on `127.0.0.1:18864` through an SSH tunnel. The teacher and a training or
scoring run do not fit on the card together, so stop the teacher before either starts.

```sh
uv run python data/lab/gpu-session/teacher.py        # serve; the tunnel follows it
uv run python data/lab/gpu-session/teacher.py stop   # free the GPU
```

In another terminal, start with one example in each group. Increasing `--per-area`
asks for further variations. Completed model calls are cached under the private lab directory.

```sh
uv run --extra lab python -m agavus.model distill \
  --model /Users/falconiere/Projects/models/gemma-4-12b-it-4bit --per-area 1
```

The command prints the content-addressed directory containing the accepted
`train.jsonl` and the full `report.json`. Set `PILOT` to that directory.
Use a fresh checkpoint directory for each student run.

```sh
uv run --extra lab python -m agavus.model sft --one-pass \
  --run data/lab/runs/q-planalto-djen-100m-60k --out data/lab/runs/gemma-student-01 \
  --bundle data/lab/export/bundles/texts-planalto-djen.json \
  --train "$PILOT/train.jsonl" --eval data/lab/dialogues/sft/dev.jsonl \
  --distillation-report "$PILOT/report.json"
```

The unified store links the reviewed examples, actual judge IDs and resulting student
checkpoint. The status dashboard follows the GPU training session on port 7863. Use independent
development dialogues and the memorization probe to evaluate a student before considering
any promotion. Coverage of other Brazilian legal subjects requires additional area packs
and source-specific evaluations.
