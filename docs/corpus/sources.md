# Corpus sources

| CLI source | What enters the store | Use |
| --- | --- | --- |
| `datajud` | TJDFT process metadata, including subject codes, issuing court and available dates | Case labeling and provenance |
| `djen` | Published TJDFT decision texts found through the configured family-law and domestic-violence terms | Lexical retrieval and eligible labeled document training |
| `statutes` | Articles parsed from configured Planalto texts or supplied local statute files | Cited answers, rule premises, retrieval and document training |

The production CLI implements these three adapters. The record schema also accepts a
`portal` source for provenance. The private reading studies use court portals and retain
their own references. Their files do not automatically enter the production index.

DataJud queries use month ranges, compact filing-date bounds and a `search_after`
cursor. The client limits request frequency and retries transient errors. DJEN keeps
each term's position separately. Network errors and inaccessible material leave gaps
in coverage. Published decisions cannot establish how many requests a court received
or how many are still pending. [Range](data-range.md) · [Ingestion](ingestion.md) · [Privacy](privacy.md)

## Case law from Advocacia Aberta (2026-12-03)

The MIT-licensed repository
[emidio-trancoso/advocacia-aberta](https://github.com/emidio-trancoso/advocacia-aberta) keeps
STF and STJ súmulas, the STJ's Jurisprudência em Teses, STJ repetitive themes, STF
general-repercussion themes, STF Informativo entries and STJ decision summaries as JSON, each
with its official URL. A clone sits in `<data_dir>/external/advocacia-aberta/src` as data only
(its code never runs). `python -m agavus.corpus.jurisprudence` keeps the precedents on family law
or domestic violence and writes `<data_dir>/lab/jurisprudence/precedents.jsonl`: id, kind,
court, number, title, verbatim text, date, `origin_ref` (the official URL) and `source` (repo,
commit, license). Cancelled súmulas are left out. Long decision summaries must name a core
subject (Maria da Penha, alimentos, guarda, divórcio, união estável...) in their first 300
characters, which keeps tax or procedure cases that only mention a spouse or "adoção do rito"
out. First run (commit 9577c7197ab0): 483 precedents (STJ: 256 theses, 18 súmulas, 14
repetitive themes, 133 decisions; STF: 10 súmulas, 28 themes, 24 Informativo entries). The same
repository's statute files fill gaps in the Planalto index (e.g. CPC art. 497).
