# DocStruct — consolidated roadmap

Written 2026-08-16. **This file supersedes `futureplans.md` and
`implementation_plan.md` §1–§7 as the work queue.** Both are kept for their history;
where they disagree with this file, this file is newer. `to-do.md` remains the short
"where we are" scratchpad, `notes.md` remains the durable record, and
`paper/IMPROVING-THIS-PAPER.md` remains the paper-specific plan.

Every item below was checked against the code on 2026-08-16, not carried forward on
faith. Several items in the older files were already done and are marked as such.

---

## 0. Done — do not redo

| Item | Evidence |
|---|---|
| OHR-Bench, three relevance modes, 7 tools | `reports/ohr_report_{page,span,region}.md` |
| Region threshold swept 0.1–1.0 | `reports/ohr_region_threshold_sweep.json` |
| Section boundaries vs publisher JATS, 134 papers | `reports/section_scores.md` |
| Determinism, 95/95 documents, 5,810 chunks | `reports/determinism.json` |
| Paper reframed around the relevance-rule finding, cut to 8pp | `paper/main.tex` |
| Bibliography verified against the arXiv API | `paper/REFERENCES_TO_VERIFY.md` |
| `pip install docstruct-rag` packaging + API | `docs/API.md`, `dist/` |
| Corpus break traced and 56 documents recovered | `notes.md` Stage 24/25 |

**Stale claims corrected while consolidating.** `implementation_plan.md` §10 says
`pipeline_mode` "never landed" and bootstrap CIs are "entirely unbuilt". Both are
wrong as of today: `pipeline_mode` has 15 references in `docstruct/`, and
`eval/stats.py` provides `bootstrap_ci` and `paired_bootstrap`, which the paper
already reports. Two other claims in that audit are still accurate and appear below.

---

## 1. Blocking / in flight

### 1.1 Internal corpus — recovered to 56 of 92
`scripts/recover_v6_corpus.py` re-fetches by arXiv id into `data/arxiv-v6/`, verified
against the gold. The 36 documents that appear in no committed manifest are lost
unless a backup exists outside the repo — **check any Colab Drive
`docstruct_bench/corpora/` folder before writing them off.**

Consequence for the paper: internal numbers are re-measured on the 56-document subset
and reported as such. The 92-document figures are not reproducible and are not
presented as though they were.

### 1.2 Re-run internal benchmark and ablations on the 56
The reason the corpus mattered.

---

## 2. CPU-only, no new data — do these next

### 2.1 Reading order: done
Columns are split at real gutters (`notes.md` Stage 39), which replaced `BAND_SPLIT`.

### 2.2 MinerU baseline — free, and the field expects it
OHR-Bench's `retrieval.zip` **already contains MinerU's parse of the exact pages**, so
this is a read from disk: no inference, no GPU, no new dependency. Label the row
"MinerU parse + page chunking" rather than "MinerU", because that is what it is.
Carried over from `futureplans.md` §4 and still accurate.

### 2.4 Diagnose the worst documents rather than tuning blind
`implementation_plan.md` §7.2: the outlier documents sit far below the corpus range.
Dump their block/chunk output and find the real failure mode before touching general
heuristics. Re-identify the outliers on the recovered corpus first — the old document
numbers refer to papers that are no longer on disk.

### 2.5 Paper edit list (paper-structure survey, notes.md)
Explicit research questions; limitations split into internal / external / construct
validity; corpus prose turned into a table; an artifact statement. All writing.

### 2.6 Multi-evidence questions scored as a whole: done
All-evidence recall was added on 2026-12-24, with intervals resampled by document
(`notes.md` Stage 35). The problem as written on 2026-12-20: `fetch_financebench.py` explodes a question with N evidence blocks
into N independent gold rows, and Recall@k is `any(flags)` per row. A tool that
retrieves the page-40 evidence but misses page 62 still scores full on the page-40
row, so cross-page answers are never checked for completeness. The duplicated rows
also over-weight multi-evidence questions and make the bootstrap CIs too narrow,
since rows from one question are resampled as if independent. Fix: group rows by
`source_chunk_id`, add an all-evidence recall (1 only if top-k covers every evidence
row of the question), and bootstrap over questions, not rows. Re-scoreable offline
from `--dump-scores` runs, no GPU.

---

## 3. Needs a GPU

### 3.1 The 14-flag gated sweep
Every gated feature in `config.py` is shipped, unit-tested and default-OFF because
nothing measured it. `scripts/_sweep.sh`. Outstanding for three sessions.

### 3.3 FinanceBench for borderless tables only
Not a retrieval leaderboard (`notes.md` Stage 19). The removed vision detector found
122 tables on `3M_2018_10K` against pdfplumber's 4, so geometry has room to
improve here. Needs a detection metric, not a retrieval one.

### 3.4 DocLayNet val split
The detection-layer mAP rests on two hand-annotated documents. Also the only cheap
route to calibrating the `# unvalidated` confidence constants.

---

## 4. Open decisions — do not settle these without numbers

- **Expand the 5-label set?** Only `formula` and `footnote` have a
  plausible chunking consequence.
  `Chunk.chunk_type` is public API, so this is a breaking change.
- **v8 gold regeneration?** Measured: gpt-4.1 kept 2 of 6 pairs against gpt-oss:120b's
  3 of 6. No quality argument, only speed — and it would invalidate comparability with
  every v6 number.

---

## 5. Known defects

| Defect | State |
|---|---|
| Full-width blocks extracted across the column gutter | **Fixed** by splitting at gutters before lines are built (`notes.md` Stage 39). |
| Full-width elements sort after the columns | **Fixed**, same change. |
| `fetch_dataset_v2.py` dedupes against the manifest, not disk | **Known since `futureplans.md`**, and it is what destroyed the corpus. Do not revive that script without fixing it to key on `arxiv_id`. |
| 8 min to parse a figure-dense paper; 4h for a 200-page filing | Open. Sharpest practical limitation; two candidate fixes in `notes.md` Stage 18. |

---

## 6. Needs you, not me

1. **Publish to PyPI** — `twine upload dist/*` with your token. Everything else is done and validated.
2. **Affiliation and co-authors** in `paper/main.tex`.
3. **Send the paper to your professors** — it is submittable now.
4. **Hand `paper/REFERENCES_TO_VERIFY.md` to another model** — 7 entries have no arXiv id or DOI and were not machine-checkable.
5. **Check for a corpus backup** on Colab Drive for the 36 unrecovered documents.
