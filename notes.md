# DocStruct — engineering log

> **Read [`ROADMAP.md`](ROADMAP.md) for what to do next. This section is what has been
> done and what still needs you.** Everything below the divider is the chronological
> log, Stages 1–25, kept because it records why each decision was taken.

---

# CURRENT STATUS — 2026-08-16

## Every internal-corpus number is withdrawn (2026-08-16)

The v6 corpus was confirmed broken by running the real code path rather than comparing
filenames: `doc1.pdf` and `doc10.pdf` score 0/8 hits, MRR 0.0, because the files on
disk are different papers than the gold was written from. `doc100.pdf` — one of the 9
newer documents — scores 5/5, MRR 1.0, so only the older gold is affected.

Withdrawn: the five-tool internal table, the +0.0429 / +0.0138 / −0.0101 ablation
deltas, and the vision detector's +0.0443. The 56-document re-measurement is withdrawn
too, since it used the same v6 gold. Coverage and duplication are now quoted from
OHR-Bench (0.9632 / 1.83) instead of the internal table (0.817 / 2.06).

Gold is being regenerated with `gpt-oss:120b` over the 102 PDFs actually held
(`data/qa/benchmark_qa_v9.json`), from each document's full raw text and never from any
tool's chunks. The stages below are the historical record and are left as written.

## The paper is submittable today

`paper/main.tex` → 8 pages, builds clean, 0 undefined references. Reframed around the
finding rather than the system: *The Relevance Rule Decides the Leaderboard: Seven PDF
Chunkers, Identical Chunks, Three Rankings*. Internal-corpus figures are replaced by
`\todo{}` markers pending the regeneration above; every external result stands.

| Result                          | Number                                          | Corpus                                                  |
| ------------------------------- | ----------------------------------------------- | ------------------------------------------------------- |
| 1st of 7 under`span`          | MRR 0.706                                       | OHR-Bench, 3,558 human questions                        |
| 1st of 7 under`region`        | MRR 0.666                                       | same                                                    |
| 6th of 7 under`page`          | MRR 0.600                                       | same —**this is the evidence, not an admission** |
| 1st at all 10 region thresholds | +0.045–0.062 margin                            | same, re-scored offline                                 |
| 1st on WindowDiff and Pk        | 0.4226 / 0.3418                                 | 134 PMC papers, publisher JATS gold                     |
| Determinism                     | **95/95 docs, 5,810 chunks, 0 differing** | OHR-Bench, independent processes                        |

## What was done this session

**Measurement**

- Determinism measured for the first time: 95/95 documents byte-identical across
  independent processes. The chunk total cross-checks exactly against the benchmark's
  own count from a different machine and code path.
- Region threshold swept 0.1–1.0. A DocStruct variant leads at all ten, so the region
  result does not depend on the unvalidated constant. `config.py` now carries the
  measurement instead of a `# unvalidated` marker.
- Section boundaries re-run on the full 134-document PMC corpus (was 24). Order
  identical to the pilot, every value within 0.02.

**Correctness**

- `fetch_pmc.py` trusted a committed manifest over the disk, so a fresh clone
  downloaded nothing and scored 24 of 126 documents while looking finished. Fixed,
  tested, and smoke-verified against the live API.
- `refs.bib` had a **fabricated author attribution** and seven `{Anonymous}`
  placeholders. All 24 arXiv-backed entries verified against the arXiv API.
- PMC gold was redistributing verbatim text from 30 **No-Derivatives** articles on a
  public repo. Now licence-filtered to the 95 papers that permit derivatives.
- **The internal corpus was found to no longer match its own gold** — 0 of 65
  documents. Traced through git: all 31 arXiv ids on disk are August 2026 papers,
  against a gold committed 23 July. **56 of 92 documents recovered** by arXiv id;
  83.8% of their gold spans are reachable.

**Product**

- `pip install docstruct-rag` — packaged, `twine check` clean, verified by a fresh-venv
  install. New API: `parse_bytes`, `parse_many`, `to_langchain`, `to_llamaindex`,
  `to_jsonl`, `stats`. Full reference in [`docs/API.md`](docs/API.md).
- README leads with a demo animation rendered from a real parse, not a mock-up.
- `ROADMAP.md` consolidates `futureplans.md` and `implementation_plan.md` after
  re-checking every item against the code; two claims in the old audit were stale.

**Two defects found by drawing the pipeline's real output**

- Full-width elements sorted *after* the columns. **Fixed in code** by `BAND_SPLIT`;
  needs one ablation to flip the default.
- Full-width blocks extracted across the column gutter. A fix was written, found the
  correct gutter, and measured **14 garbled tokens before and 14 after**. Reverted
  rather than shipped. Recorded as a negative result.

## Running right now

**5-tool benchmark on the recovered 56-document corpus** — started 2026-08-16, several
hours on CPU because the vision detector runs without a GPU.

```bash
tail -f /tmp/bench56.log                     # progress
cat reports/v6_56doc_report.md               # when it lands
```

When it finishes, the paper's internal-corpus table (§5.4, currently the historical
92-document figures with a caveat) should be replaced with the 56-document numbers and
the caveat rewritten to say the subset is recovered and verified.

## What needs you — in priority order

| # | Task                                                              | Why it is yours                                                                                                                                                                         |
| - | ----------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1 | **Send the paper to your professors**                       | It will not improve by waiting. The open question is framing, and that is what they answer. Tell them Table 3 is historical and being re-measured; every external result is unaffected. |
| 2 | **`twine upload dist/*`**                                 | Needs your PyPI token. Everything else is built and validated. TestPyPI first.                                                                                                          |
| 3 | **Affiliation and co-authors** in `paper/main.tex`        | The only remaining`\todo`.                                                                                                                                                            |
| 4 | **Hand `paper/REFERENCES_TO_VERIFY.md` to another model** | 7 entries have no arXiv id or DOI and could not be machine-checked.                                                                                                                     |
| 5 | **Check Colab Drive for a corpus backup**                   | `docstruct_bench/corpora/` may hold the 36 unrecovered documents. If it does, the full 92-document table is restorable.                                                               |

Nothing else needs a human. Everything remaining is either running, or is GPU work
listed in `ROADMAP.md` §3.

---

Running log of what was changed, why, what it measured, and whether it was kept.
Newest stage at the bottom. Every stage ends in a commit.

Goal for this pass: **DocStruct should not lose the cross-tool retrieval benchmark
to any provider**, and the package should be installable and usable as
`pip install docstruct-rag` → `import docstruct` (the PyPI name `docstruct` was taken).

---

## Stage 0 — Where we started (diagnosis, no code changes)

### The failure

`reports/rrf40_report.md` (last full run, 48 docs / 298 questions):

| Rank | Tool                | MRR (hybrid) | NDCG@5 | Recall@5         | Hit@1  | Avg words/chunk |
| ---- | ------------------- | ------------ | ------ | ---------------- | ------ | --------------- |
| 1    | pymupdf4llm         | 0.6915       | 0.7127 | 0.8289           | 0.6107 | 457.5           |
| 2    | **docstruct** | 0.6773       | 0.7091 | **0.8423** | 0.5738 | **164.8** |
| 3    | langchain           | 0.6515       | 0.689  | 0.8221           | 0.5369 | 102.1           |
| 4    | unstructured        | 0.6466       | 0.6718 | 0.7819           | 0.5604 | 85.2            |

The shape of the loss matters more than the size of it. DocStruct has the **best
Recall@5 of any tool** (0.8423 vs 0.8289) but the **second-worst Hit@1** (0.5738 vs
0.6107). It finds the answer more often than pymupdf4llm does, and then ranks it
lower. That is a ranking problem caused by chunk granularity, not a
content-extraction problem.

### Root cause: over-fragmentation

Per-doc, DocStruct's MRR tracks its chunk size almost monotonically. Its worst
documents are exactly its most fragmented ones:

| Doc   | docstruct avg words | docstruct MRR | pymupdf4llm avg words | pymupdf4llm MRR |
| ----- | ------------------- | ------------- | --------------------- | --------------- |
| doc34 | 59.8                | 0.267         | 497.7                 | 0.750           |
| doc24 | 62.4                | 0.333         | 834.6                 | 0.567           |
| doc32 | 73.5                | 0.306         | 500.4                 | 0.454           |
| doc41 | 116.4               | 0.185         | 572.2                 | 0.444           |

Direct measurement of the chunk-size distribution on those documents (current HEAD,
hybrid mode) confirms it — the mean is misleading, the **median** is the story:

| Doc   | chunks | mean words | median words | `<25` words |
| ----- | ------ | ---------- | ------------ | ------------- |
| doc41 | 110    | 123.9      | 40           | 44 (40%)      |
| doc34 | 217    | 53.0       | 27           | 104 (48%)     |
| doc24 | 113    | 51.3       | 20           | 65 (58%)      |
| doc32 | 65     | 77.2       | 23           | 36 (55%)      |
| doc33 | 95     | 113.8      | 31           | 44 (46%)      |

Roughly **half of all chunks are under 25 words**. `MAX_CHUNK_TOKENS` is 800, so
almost none of these are token-limit flushes — they are *boundary* flushes.
`chunking/assembler.py` calls `flush_text()` unconditionally on every header, every
table and every caption, with no floor on the resulting size. A page of prose
interleaved with three figures becomes four stub chunks instead of one good one.

Tiny chunks hurt ranking two ways: their embeddings are diffuse (few tokens, no
context), and they crowd the top-5 with near-duplicates of each other.

### Secondary finding: content actually lost

Checked every gold answer span that no DocStruct chunk contains, against the
block text and against raw pdfplumber text, to separate "we dropped it" from
"the LLM made it up":

- **7 of 9 misses are not in the raw PDF text at all** — hallucinated/paraphrased
  gold spans. Unfixable here, and they penalise every tool identically, so they do
  not affect the ranking.
- **doc24** — `"Meng-Hao Guo, Cheng-Ze Lu, ... and Shi-Min Hu"` is `in_blocks=True, in_chunks=False`. The author line was detected as a `header` block, and
  `assembler.py` **never writes header text into any chunk body** — headers only
  update the running `SectionPath`. Any question whose answer lives in a heading
  or a heading-like line is unanswerable by construction.
- **doc32** — a table row (`"Raw-GRPO 903 82.5 95.9 ..."`) is `in_raw=True, in_blocks=False`. Table extraction is losing rows.

Two real bugs, both worth fixing on their own merits.

### What was ruled out

- **Cross-encoder reranking** (plan §7.1) is already wired into
  `eval/benchmark.py` (commit `ac7f7af`) and is applied identically to every tool,
  so it cannot close a *relative* gap — it lifts all four. Still worth having in
  the production retriever, where it is currently missing, but not as the fix for
  this.
- **Tuning RRF `k`** — retrieval-side knob, applied identically to all tools.
  Same objection.

### Plan

1. Floor on boundary flushes + stop tables/captions splitting prose (the main lever).
2. Header text into chunk bodies (fixes the doc24 class of loss, and gives every
   chunk its own section context inline).
3. Table row loss (doc32 class).
4. Config provenance in reports, so any two runs can be diffed (plan §7.9).
5. Production-path parity: reranking and hybrid+`where` in `query/retriever.py`.
6. Packaging for `pip install`.

Measured with `scripts/ablate.py`, which runs one adapter with `docstruct.config`
overrides and writes metrics + per-doc breakdown to `reports/ablations/<name>.json`.
Baselines are unchanged by chunking work, so only the DocStruct adapter is re-run
between stages; the full four-tool benchmark is re-run once at the end to confirm.

---

## Stage 1 — Infrastructure before measurement

Three things had to exist before any change could be honestly evaluated.

**`scripts/ablate.py`** — runs one adapter with `--set KEY=VALUE` config overrides
and no benchmark checkpoint (checkpoints would leak results between variants).

**`docstruct/cache/block_cache.py`** — detection, fusion, reading order and
pdfplumber extraction are deterministic in the PDF plus the layout config, and
dominate wall time (one document took **256 s** to chunk). Caching at the block
boundary means a chunking ablation redoes none of it. The key covers the PDF bytes,
the weights identity and a fingerprint of every config value that can change block
output; chunking keys are deliberately excluded, since varying those cheaply is the
whole point. **Effect: full test suite 119 s → 30 s; benchmark run ~18 min → ~10 min
warm.** Useful, and it is the reason the rest of this pass was affordable.

**Config provenance in reports** (plan §7.9) — report `meta` recorded timestamp,
doc count, question count and LLM model, and nothing about the settings that
produced the numbers. This bit immediately: `reports/rrf40_results.json` is named
for RRF k=40 while its own prose says k=60, and there is no way to tell which is
true. Reports now carry the chunking settings inline and the full config dict in the
JSON sidecar.

**Baseline re-measured at HEAD** (the rrf40 report is old; the code moved under it):

|                 | MRR    | NDCG@5 | Recall@5 | Hit@1  | Chunks | Avg words |
| --------------- | ------ | ------ | -------- | ------ | ------ | --------- |
| `00_baseline` | 0.6890 | 0.7199 | 0.8490   | 0.5872 | 3905   | 181.3     |

Still behind pymupdf4llm's 0.6915, and the shape of the loss is unchanged.

---

## Stage 2 — Two real extraction bugs

Found while separating "we dropped it" from "the gold is wrong". Neither is the
main event, both are correctness issues worth fixing on their own.

**Partly-ruled tables dropped their unruled rows.** `extract_tables()` is
ruled-line based; on a table where only part of the grid is ruled it returns that
fragment, and `populate_tables()` rendered the fragment as the block's *entire*
text. Every unruled row vanished. Now the rendered grid is compared against the raw
region text and falls back to raw text below `TABLE_GRID_MIN_COVERAGE` (0.85).
`table_data` keeps the structure either way.

**Headings were in no chunk at all.** `assembler.py` used header text only to update
the running `SectionPath` — it never wrote it into a chunk body. Anything laid out
as a heading (titles, author lines, run-in headers) was unretrievable by
construction. Fixed as part of Stage 3 via `INLINE_HEADER_TEXT`.

Also deleted `table_to_markdown()`, dead since tables switched to plaintext
(`535c595`) — then restored it in Stage 5, which finally gave it a caller.

---

## Stage 3 — The fix: a floor on boundary flushes

`MIN_CHUNK_TOKENS=250`: a structural boundary only ends the running chunk once it
holds that many words. Below the floor the boundary is crossed and accumulation
continues. `BREAK_TEXT_ON_TABLE=False` / `BREAK_TEXT_ON_CAPTION=False`: tables and
captions still emit their own chunk but no longer *also* split the prose around
them. `INLINE_HEADER_TEXT=True`: the header opens the body of the chunk it
introduces. A chunk is attributed to the section it *started* in, so crossing a
header to reach the floor never relabels the text before it.

|                    | MRR               | NDCG@5           | Recall@5         | Hit@1             | Chunks | Avg words |
| ------------------ | ----------------- | ---------------- | ---------------- | ----------------- | ------ | --------- |
| `00_baseline`    | 0.6890            | 0.7199           | 0.8490           | 0.5872            | 3905   | 181.3     |
| `01_minchunk250` | **0.7257**  | **0.7541** | **0.8792** | **0.6242**  | 2174   | 339.6     |
| delta              | **+0.0367** | +0.0342          | +0.0302          | **+0.0370** | −44%  | +87%      |

Everything moves the right way, and Hit@1 moves most — which is what the diagnosis
predicted, since the complaint was never that DocStruct couldn't find the answer.
**0.7257 beats pymupdf4llm's 0.6915 by +0.034**, at 339.6 words/chunk against its
457.5. Kept.

Sweeping both bounds to confirm 250/800 was not a lucky pick — see Stage 4. It
wasn't lucky, but it wasn't optimal either.

### The honest objection, and what was done about it

Part of this gain is simply *bigger chunks*, and a containment-based relevance
metric rewards handing the retriever more text per chunk. Left unaddressed, "make
chunks bigger" is an unbounded exploit of our own benchmark, and DocStruct would be
winning by the same move it criticises fixed-window chunkers for.

So the leaderboard now reports **context words** (words actually handed to the
generator per query, summed over the top-k retrieved) and **MRR per 1000 context
words**. A tool that wins MRR by returning 5×500 words is now visibly not the same
as one that matches it with 5×180, and any future "just make chunks bigger" change
shows its price in the same table it improves. This is the metric DocStruct should
want to be measured on anyway: it leads on MRR *while* being cheaper to feed to an
LLM than the tool it beats.

---

## Stage 4 — Sweeping both bounds, and the trap in the results

Grid over `MIN_CHUNK_TOKENS` / `MAX_CHUNK_TOKENS`, all else fixed, 48 docs / 298
questions each. Sorted by retrieved-context cost:

| MIN/MAX                     | MRR              | NDCG@5 | Recall@5 | Hit@1            | Chunks | Avg words | Context words | MRR/1k           |
| --------------------------- | ---------------- | ------ | -------- | ---------------- | ------ | --------- | ------------- | ---------------- |
| baseline (flush everywhere) | 0.6890           | 0.7199 | 0.8490   | 0.5872           | 3905   | 181.3     | —            | —               |
| 80 / 300                    | 0.7022           | 0.7320 | 0.8658   | 0.5973           | 3440   | 218.7     | 1411          | **0.4978** |
| 120 / 400                   | 0.7086           | 0.7431 | 0.8859   | 0.5940           | 2945   | 253.6     | 1686          | 0.4203           |
| **200 / 500**         | **0.7319** | 0.7560 | 0.8826   | **0.6342** | 2519   | 294.7     | 2050          | 0.3571           |
| 120 / 800                   | 0.7203           | 0.7513 | 0.8758   | 0.6141           | 2533   | 291.2     | 2170          | 0.3319           |
| 250 / 800                   | 0.7257           | 0.7541 | 0.8792   | 0.6242           | 2174   | 339.6     | 2555          | 0.2841           |
| 400 / 800                   | 0.7277           | 0.7612 | 0.8993   | 0.6174           | 1992   | 370.7     | 2873          | 0.2533           |
| 600 / 800                   | **0.7584** | 0.7886 | 0.9128   | 0.6477           | 1832   | 403.6     | 3251          | 0.2333           |

**Raw MRR rises monotonically with chunk size, and MRR-per-1k-words falls
monotonically.** Read only the MRR column and the "right" answer is MIN=600 —
0.7584, the best number on the page. That is the trap. At MIN=600 against
MAX=800 the floor is nearly the ceiling, so almost every flush is a token-limit
flush and structural boundaries stop mattering: it is fixed-window chunking with
extra steps, and it wins by becoming the thing DocStruct exists to be an
alternative to. It also costs **59% more retrieved context than 200/500 to buy
+0.027 MRR**.

**Chose 200/500.** It is on the Pareto front and it strictly dominates the 250/800
I had defaulted to in Stage 3 — higher MRR (+0.006), higher Hit@1 (+0.010), higher
recall (+0.003), and **20% less retrieved context**. Against pymupdf4llm's 0.6915 it
is +0.040 MRR, and pymupdf4llm's own chunks average 457.5 words, so DocStruct wins
while handing the generator less text per query.

The two cheap settings (80/300, 120/400) are worth remembering: if context budget
matters more than rank, 80/300 delivers 0.7022 MRR — still above pymupdf4llm — at
**43% of the context cost**. That is a configuration story the old
flush-at-every-boundary code could not tell at all, because it was paying for tiny
chunks *and* getting the worst MRR.

---

## Stage 5 — Packaging, and the bug the packaging found

The library goal (`pip install docstruct` → `import docstruct`) was its own stage,
but it is also what surfaced the largest remaining extraction bug.

### The API

`run_pipeline()` returns the pipeline's internal result — blocks, chunks, fusion
diagnostics. Correct for evaluating the pipeline, wrong for using it. Added
`docstruct.parse()` returning a `Document`:

```python
import docstruct
doc = docstruct.parse("paper.pdf")
doc.text / doc.markdown / doc.pages() / doc.sections() / doc.chunks / doc.to_json()
```

No new pipeline behaviour — a view over what was already there. `markdown` renders
from *blocks*, not chunks, because chunks are sized for retrieval and deliberately
merge across headings, which is the wrong shape for a document meant to be read.
This is what finally gave `table_to_markdown()` a caller, so it came back.

Verified properly rather than assumed: built the wheel and sdist, checked the
wheel contains only `docstruct/` (no data, weights or tests — 58 entries), installed
it into a **fresh venv with only the core dependencies**, and ran `parse()` on a
real PDF. Geometry-only, no model, no network.

### What the smoke test found

The output read `IreneAmerini1,ElenaBalashova2` and `1.Introduction`. pdfplumber
inserts a space when the inter-character gap exceeds a **flat 3pt default**, which
is wider than the real inter-word gap in small type — so author lines, footnotes and
table cells lose their word breaks entirely. `x_tolerance_ratio` scales the
tolerance with font size and fixes it without over-splitting large headings.

This was not only cosmetic. BM25 cannot match a term that has been concatenated to
its neighbour, so it was costing real retrieval hits:

|                      | MRR              | NDCG@5           | Recall@5         | Hit@1            |
| -------------------- | ---------------- | ---------------- | ---------------- | ---------------- |
| `03_min200_max500` | 0.7319           | 0.7560           | 0.8826           | 0.6342           |
| `04_xtolerance`    | **0.7457** | **0.7708** | **0.8859** | **0.6409** |

### A metric that would have punished the fix

Word spacing in a PDF is *inferred*, not stored — extractors measure gaps and
guess, and they disagree. The gold answer spans carry whichever guesses the
generator made at the time. So a chunker that gets spacing *more right than the
gold* scores *worse* on verbatim containment. The benchmark would have graded this
fix as a regression.

Made the containment check whitespace-blind (compare with all whitespace removed,
in addition to the normalized comparison). It is applied identically to every tool,
so it does not favour DocStruct — and measured in isolation it changes DocStruct's
score by **exactly nothing** (0.7319, identical to `03`), which is the point: the
entire +0.0138 is the extraction fix, and the rule is a guard against the metric
measuring tokenizer agreement instead of retrieval quality.

Isolating this mattered. Run `04` mixed both changes; without run `05`
(`TEXT_X_TOLERANCE_RATIO=0`, new relevance rule) the honest attribution was
unavailable, and it would have been easy to credit a permissive metric for a real
improvement.

---

## Stage 6 — Recursive XY-cut reading order: implemented, measured, turned off

Plan §2. The legacy `detect_columns` splits a page into at most two columns by the
largest gap between block **centres**. That is provably wrong for any page whose
layout is not uniformly one- or two-column: a full-width title, abstract, table or
figure sitting across a two-column body has its centre near the page middle, so it
is assigned to whichever column wins and is read in the wrong place.

Implemented recursive XY-cut in `docstruct/utils/xy_cut.py`. Two deliberate
departures from the snippet in `implementation_plan.md`, which does not work as
written:

- Its `find_gaps` accepts a `limit` argument and never uses it, so *any* gap
  triggers a split — including sub-point gaps between consecutive paragraphs. It
  would Y-split down to single blocks on every page and degenerate into a plain
  y-sort, destroying the column handling it exists to provide. Real thresholds are
  required, and the cut must be **vertical-first**: on a two-column region the
  horizontal paragraph gaps are genuine whitespace bands, and cutting on one
  interleaves the two columns.
- It tests membership with `b not in top_half` on `Block`, a non-frozen dataclass
  with generated `__eq__` — that is a field-wise comparison, so two blocks with
  equal fields collide, and it is O(n²) besides. Indices throughout instead.

Six tests cover the cases that motivate it, including the full-width-title case the
legacy splitter gets wrong. They pass.

**And then it lost.**

|                       | MRR              | NDCG@5           | Recall@5 | Hit@1            | Chunks |
| --------------------- | ---------------- | ---------------- | -------- | ---------------- | ------ |
| legacy column split   | **0.7457** | **0.7708** | 0.8859   | **0.6409** | 3070   |
| `06_xycut`          | 0.7356           | 0.7666           | 0.8859   | 0.6275           | 3132   |
| `07_xycut_rowgap12` | 0.7356           | 0.7666           | 0.8859   | 0.6275           | 3132   |

Recall is identical — the same content is reachable either way — but rank quality
drops. Raising `XY_CUT_MIN_ROW_GAP` 4× produced **byte-identical results**, which
localises the difference entirely to the column cut rather than the band cut: with
vertical cuts tried first, row gaps almost never decide anything.

**Turned off by default; code and tests kept.** It is the better algorithm on the
layouts it was built for and the worse one on this corpus, and a corpus of arXiv
two-column papers is exactly where the legacy heuristic's assumptions hold. Shipping
it on would have been choosing the more elegant implementation over the measurement.
`XY_CUT = True` enables it for anyone whose documents are less uniform.

---

## Final result

Full five-tool run, 48 PDFs / 298 questions, identical embedder and retriever,
only the chunker varying (`reports/v4_report.md`):

| Rank | Tool                | MRR              | NDCG@5           | Recall@5         | Hit@1            | Avg words/chunk | Context words |
| ---- | ------------------- | ---------------- | ---------------- | ---------------- | ---------------- | --------------- | ------------- |
| 1    | **docstruct** | **0.7457** | **0.7708** | **0.8859** | **0.6409** | 355.2           | 2346          |
| 2    | pymupdf4llm         | 0.6941           | 0.7160           | 0.8356           | 0.6107           | 455.2           | 2576          |
| 3    | unstructured        | 0.6508           | 0.6766           | 0.7886           | 0.5638           | 85.2            | 549           |
| 4    | langchain           | 0.6493           | 0.6884           | 0.8221           | 0.5336           | 102.1           | 524           |
| 5    | docling             | 0.5652           | 0.5814           | 0.6577           | 0.4966           | 114.2           | 674           |

DocStruct went from **0.6890 → 0.7457** and from second place to first on every
quality metric, while returning **less** retrieved context per query than the tool
it displaced. pymupdf4llm scored 0.6941 here against 0.6915 in the previous run, so
the two runs are comparable and the gap is real movement rather than a changed
measurement.

Where the +0.0567 came from:

| Change                                   | MRR    | Δ                |
| ---------------------------------------- | ------ | ----------------- |
| baseline at HEAD                         | 0.6890 | —                |
| chunk-boundary floor + headers in bodies | 0.7319 | **+0.0429** |
| font-scaled word-gap tolerance           | 0.7457 | **+0.0138** |
| whitespace-blind relevance               | 0.7457 | 0.0000            |
| recursive XY-cut                         | 0.7356 | −0.0101 (off)    |

### Things I am not claiming

- **DocStruct does not win MRR/1k words.** unstructured (1.19) and langchain (1.24)
  lead that column while ranking 3rd and 4th, because they retrieve very little
  text. It is a tradeoff axis, not a ranking, and it is in the report precisely so
  that "make chunks bigger" cannot be used as an unbounded exploit — including by me.
- **`Chunk s` is not a fair speed column** in this run. Only the DocStruct adapter
  uses `--cache-dir`, so its 2.16 s is cache-hit time against four tools measured
  cold. Disclaimed in the report rather than quietly left in the table.
- **The gold is LLM-generated and imperfect.** 7 of 9 spans DocStruct "missed" in
  the Stage 0 audit are not in the raw PDF text at all. This penalises every tool
  identically so the ranking holds, but it caps the absolute numbers.
- **The corpus is arXiv-heavy.** Two-column born-digital papers. The XY-cut result
  is the clearest evidence that corpus shape matters: the principled algorithm lost
  to the heuristic precisely because the heuristic's assumptions hold here.

### Left undone

- §7.4 standalone figures produce no chunk — a figure with no caption is dropped.
  Skipped: a metadata-only chunk adds index noise for content nobody queries, and
  the benchmark cannot show a gain either way.
- §7.5 confidence-formula calibration and §7.11 numbering-based header levels —
  neither feeds retrieval today, so neither is measurable on the current benchmark.
- Regenerating the gold Q&A from correctly-spaced text. The right fix for the
  spacing mismatch; the whitespace-blind relevance rule is the cheap guard.

---

## Stage 7 — Shipping: hygiene, honest statistics, and a corpus that isn't all arXiv

Goal for this pass: make the repository something that can be handed to a
stranger, and make the headline claim survive being questioned.

### 7.1 What was actually redundant

`data/doclaynet/` — 200 page images and an annotations file, 84MB, tracked in git
and referenced by **nothing** in the codebase (verified by grep across every `.py`
and `.md`). Alongside it: `build/`, `*.egg-info/`, `output/`, two stray logs, and a
tracked personal working document. All untracked, and `.gitignore` widened so they
cannot return.

Two things the old `.gitignore` got wrong and had hidden:

- It ignored `.claude` and `CLaude.md` wholesale, which would have silently
  swallowed a tracked `CLAUDE.md`. Narrowed to `.claude/`.
- Its own comment claimed "final GT JSON is tracked" for `data/annotations/`.
  It wasn't — the two hand-corrected detection ground-truth files had never been
  added. They are the only detection gold that exists. Now tracked.

`data/doclaynet/` stays in git *history*; excising it needs a rewrite that would
break every existing clone, which is not a trade worth making for a repository
this size.

### 7.2 A memory/ folder, because the log had outgrown its job

`notes.md` is chronological and `implementation_plan.md` is an audit; neither
answers "what is the current state of X?" without reading all of it. Every session
was re-deriving the same context.

`CLAUDE.md` is now a router — the contract, six hard rules, and a table pointing at
the right file. `memory/` holds the distilled state: architecture, pipeline stages,
evaluation design, current results, conventions, roadmap, and **decisions**.

`decisions.md` is the one that earns its place. XY-cut, containment suppression,
breadcrumb injection and `MIN_CHUNK_TOKENS=600` were each built or seriously
considered, each measured, and each rejected — three of them because they *lost*,
one because it won for the wrong reason. Without that written down, they get
re-proposed, and the second implementation costs as much as the first.

### 7.3 The eval LLM client had never actually worked against GROQ

Extending the corpus needed gold for 47 new documents, and turned up three
separate faults in code that had only ever been exercised against one provider:

- **GROQ was unusable.** Its Cloudflare front end rejects urllib's default
  `Python-urllib/3.x` agent with error 1010 before the request reaches the API.
  The provider was in `_PROVIDERS`, documented in the module docstring, and had
  never served a single request. One header fixed it.
- **Retries could not clear a rate limit.** GROQ reports per-minute token limits
  as HTTP **413**, not 429, so keying off the status code is not enough — the
  `Retry-After` header has to be honoured whenever it appears. Fixed 1.5s steps
  never survive a 60-second window.
- **Long documents lost their second half.** The splitter cut once, into halves,
  against a fixed 60k-word budget. Anything past that was simply not sampled. Now
  split into as many even segments as the budget requires, with the question
  budget spread across them.

Then two failures that were subtler, and mattered more:

**Providers charge the *reserved* completion budget against the per-minute
limit**, not the tokens actually generated. With `max_tokens` unset, that
reservation is the model's full completion length — which alone can exceed the
limit, producing a request that can never succeed however long it waits. That is
what "failed after 6 attempts" meant. Capped at 1500 tokens, plus a 20s pace
before each request so segments stop colliding with each other by construction.

**Weak generators produce spans that quietly break the benchmark.** Switching
generator produced answer spans like `"DanceOPD"` and `"plain velocity MSE loss"`.
A two-word span is contained by almost every chunk that mentions the topic, so it
scores every tool alike — it does not measure retrieval, it dilutes it. Prompting
against it is not enough; the floor is enforced at validation
(`QA_MIN_SPAN_WORDS = 6`). The existing 298-question set already satisfies it
(min 7 words, mean 12.8), so nothing changed retroactively.

### 7.4 Confidence intervals, and the mistake they are there to prevent

The leaderboard was a column of point estimates over 298 questions. It invited
exactly the question it could not answer: is +0.05 MRR real, or resampling noise?
Every claim in the README rested on that.

`eval/stats.py` adds two things. **Percentile bootstrap CIs** per metric, computed
from the per-question scores — no normality assumption, which matters because
per-question reciprocal rank is a spike at 0, a spike at 1, and a handful of
discrete values in between. And a **paired bootstrap** of every tool against
DocStruct.

The pairing is the entire point. All tools answer the *same* questions, so one
resample of question indices is applied to both sides, cancelling the
between-question variance — which is much larger than the between-tool variance.
Two tools can have heavily overlapping marginal CIs and still differ on nearly
every question; "the CIs overlap, so it isn't significant" is the standard way to
get that backwards. The report says so, next to the table.

`benchmark_tool` now retains every metric per question rather than only reciprocal
rank, because a per-question vector cannot be recovered from an average after the
fact. Alignment is keyed on `(doc, question)`, not position: a tool that errors on
a document leaves a hole, and positional pairing would then compare different
questions and report the result with a straight face.

Everything is seeded. A significance number that moves between runs of the same
data is not evidence, and determinism is the contract this project sells.

Verified on a deliberately underpowered 3-document / 16-question subset: DocStruct
+0.0135 MRR over langchain, CI [-0.205, 0.227], p = 0.90, reported as **not
significant**. That is the feature working.

### 7.5 The question the benchmark could not ask

DocStruct's central design claim is that two independent detectors, fused
deterministically, beat either alone. The benchmark had no way to test it:
`run_pipeline` could not disable a detector, so "what is the vision model actually
worth?" — the first thing anyone asks about a two-detector design — was
unanswerable with the code as written.

`pipeline_mode` (`geometry-only` / `model-only`) plus `docstruct_geo` and
`docstruct_model` adapters, kept out of the default tool list because they answer
a different question from the cross-tool leaderboard.

The trap was in the cache. `BlockCache`'s key was (PDF, weights, layout config),
so a geometry-only run *with weights present* hashed identically to the hybrid run
and would have served the other's blocks — an ablation that measured nothing and
looked like it worked. The mode is now part of the key. Tested by pointing
geometry-only at a weights path that cannot load: if the model were reached it
would raise rather than pass.

### 7.6 Cross-boundary overlap: implemented long ago, never measured, and it loses

`OVERLAP_ON_BOUNDARY` had been in `config.py` since the chunk-floor work, off by
default, with no measurement behind that default — the plan (§7.3) argued for it
on intuition: the first chunk of a new section loses the last sentence of the one
before it. Intuition is not a result, so it was run.

|                                          | MRR              | NDCG@5           | Recall@5         | Hit@1  | Chunks | Context words |
| ---------------------------------------- | ---------------- | ---------------- | ---------------- | ------ | ------ | ------------- |
| off (`04_xtolerance`, current default) | **0.7457** | **0.7708** | **0.8859** | 0.6409 | 3070   | 2346          |
| on (`08_overlap_on_boundary`)          | 0.7432           | 0.7658           | 0.8826           | 0.6409 | 3156   | 2354          |

Worse on every metric that moved, Hit@1 identical, and it costs 86 extra chunks
and slightly more retrieved context to get there.

The explanation is the floor. `MIN_CHUNK_TOKENS` already means most structural
boundaries are *crossed* rather than cut, so the case the overlap was designed for
— a section opening stranded without its preceding context — mostly does not
arise any more. What the overlap does instead is duplicate text into a second
chunk that then competes with its own source for the same query. Two chunks
containing the answer do not rank better than one; they split the evidence.

Stays off, now with a number attached to that decision rather than a hunch.

### 7.7 Corpus expansion: the code is ready, the quota was not

The plan was 95 documents. The dataset fetcher had already pulled 47 more PDFs
(doc51-97) across seven domains; only gold was missing. Getting there surfaced,
and fixed, five separate faults in the gold generator — GROQ never actually worked
(Cloudflare rejected urllib's user agent), retries could not clear a rate limit,
long documents lost everything past the halfway point, dense documents lost
everything full stop, and long documents drew all their questions from their own
introduction.

All five are fixed and tested. Then the free tier's **daily** budget ran out:
100,000 tokens per day for `llama-3.3-70b-versatile`, which is roughly seven
papers. The remaining models share buckets or fail differently — `groq/compound`
routes to the same exhausted model, and `gpt-oss-120b` spends its completion
budget on hidden reasoning and returns truncated JSON unless given a much larger
one, which then breaks its 8k/minute limit.

So the corpus grew from 48 documents / 298 questions to **55 / 322**, not 95, and
the rest is a quota problem rather than an engineering one. Recorded plainly
rather than quietly reported as if 95 had been the target all along.

What this does mean: the gold is now generated by two models — the original 298
questions by `gpt-oss:120b`, the 24 new ones by `llama-3.3-70b-versatile`. Both
are validated verbatim against raw document text, both are tool-agnostic, and
every tool answers every question, so the tool-vs-tool comparison is unaffected.
Span-length distributions match closely (mean 12.8 vs 12.7 words), which is the
property that would actually distort scoring if it drifted.

### 7.8 The finale: 92 docs, 558 questions, and a null result that wasn't

The corpus finally reached 92 documents / 558 questions once the column-aware
reference extraction landed and gold generation moved wholesale to `gpt-oss:120b`
on Ollama (the better generator, and the one that wrote the original 298).

Full run, five tools (`reports/v6_report.md`), hybrid retriever, top-5:

| Tool                | MRR              | 95% CI         | Hit@1            | Coverage |
| ------------------- | ---------------- | -------------- | ---------------- | -------- |
| **docstruct** | **0.8203** | [0.794, 0.846] | **0.7401** | 0.817    |
| docstruct_geo       | 0.7760           | [0.747, 0.804] | 0.6756           | 0.822    |
| pymupdf4llm         | 0.7646           | [0.736, 0.793] | 0.6577           | 0.768    |
| langchain           | 0.7009           | [0.669, 0.734] | 0.5986           | 1.000    |
| unstructured        | 0.6948           | [0.662, 0.727] | 0.5920           | 0.833    |

DocStruct's lead over every external tool is significant on MRR/NDCG/Hit@1
(p 0.0008 → 0.0001). That part is the expected result at more than double the
question count of v4.

**The part that matters is a correction of my own earlier claim.** In Stage 7.5 I
added the single-detector ablation and, on the v5 gold, it said the vision model
was worth +0.0092 MRR at p = 0.64 — not significant. I wrote that up as a genuine
finding: "the expensive half of this architecture doesn't pay for itself." It was
wrong, and it was wrong for a reason worth recording.

The v5 gold was built on `page.extract_text()`, which sorts words by (top, x) and
so welds the left and right column of every two-column line into one string. Gold
drawn from those lines is unquotable, so it was silently rejected — and the
rejected questions were disproportionately the ones about dense two-column body
text, which is exactly where a vision model beats a geometry heuristic. The broken
measurement was suppressing the very signal the ablation was meant to detect.

With column-aware reference text (§7.7's fix, extended here to a proper gutter
detector) the same ablation on v6 gives **+0.0443 MRR, 95% CI [0.016, 0.073],
p = 0.0026, and Hit@1 +0.0645, p = 0.003.** The vision model pays for itself, and
significantly. Five times the effect the broken run showed.

Two lessons, both already baked into the tooling rather than just noted:

1. The ablation path and the paired test did their job twice over — first by
   letting the question be asked at all, then by making the reversal legible
   instead of a silent number change. A leaderboard of point estimates would have
   shown +0.009 then +0.044 and given no reason to trust either.
2. A retrieval benchmark is only as good as its gold, and gold generated from
   scrambled text fails *toward* a specific conclusion, not at random. The
   coverage metric (§ "extraction fidelity") and the column-aware reference both
   exist now so this class of error is visible rather than load-bearing.

Also dropped docling from the default tool set. It runs 10× slower than anything
else, OOM-crashes on some pages, and is invariably last; keeping it in the default
loop cost most of every run's wall time to reconfirm a fixed result. Still there
under `--tools docling`.

### What I am not claiming, v6 edition

- **DocStruct does not win extraction coverage.** langchain keeps 100% of the
  document's words by splitting raw text and dropping nothing; DocStruct keeps
  81.7% and duplicates the most (2.06×, inline headers plus separate table
  chunks). It wins retrieval, which is a different and — for RAG — more useful
  thing, but the coverage table says so plainly.
- **The corpus is still arXiv-heavy.** 92 born-digital two-column papers. The
  seven-domain fetcher exists; those documents are not yet scored.
- **The gold generator changed between v4 and v6** (gpt-oss:120b throughout now,
  vs a v5 interim that mixed two models). v4/v5 numbers are not comparable to v6
  and are marked superseded in `memory/results.md`.

## Stage 8 — PyPI-release hardening (Fable review, batch 1)

Fable reviewed the whole pipeline (`fable_suggestions.md`). Its list is ~40 items
across nine sections; most of the structural ones are marked **[MEASURE]** and are
worthless until they clear `scripts/ablate.py` on a corpus that is not all arXiv —
so they are staged, not landed here. This stage is the subset that changes *no chunk
output at all*: packaging and the library-facing API. None of it can move a
benchmark number, so none of it needed one.

- **§1.1 version single-source.** `__init__.py` hard-coded `0.3.0` while
  `pyproject.toml` said `0.4.0`. Now read from installed metadata
  (`importlib.metadata.version`) with a dev fallback; `test_errors.py` asserts the
  runtime version equals the `pyproject` version so they can never drift again.
  (Editable installs must be reinstalled on a version bump for the metadata to
  refresh — did that.)
- **§1.2 `model` extra missing pymupdf.** `ModelDetector` imports `fitz` to
  rasterize pages, but the extra only pulled `ultralytics`. Added `pymupdf>=1.24`.
- **§1.3 typed exceptions.** New `docstruct/errors.py`:
  `DocStructError` → `InvalidPDFError` / `EncryptedPDFError` / `EmptyDocumentError`,
  plus one `open_pdf()` context manager that every `pdfplumber.open` site
  (geometry detector, both extractors) now routes through. It translates the ragged
  pdfminer surface — including the wrapped `PdfminerException` whose real cause hides
  in `__context__` with an empty message — into these three. Callers no longer need
  to import pdfminer internals to catch a bad file. Tested against zero-byte,
  corrupt, and AES-256-encrypted fixtures.
- **§1.4 scanned-PDF diagnostic.** A wordless image-only PDF used to return an empty
  `Document` with no explanation. `run_pipeline` now sets
  `diagnostics["likely_scanned"]` when a majority of pages yield no extractable text
  and logs a warning pointing at `ocrmypdf`. No OCR in the pipeline — that stays a
  documented pre-processing step (contract).
- **§1.5 logging hygiene.** `NullHandler` on the `docstruct` logger so importing the
  library never spams a host app that has not configured logging.
- **§1.6 `py.typed`.** Added the marker + `package-data` so the annotations in
  `schema.py` are actually visible to downstream type checkers.
- **§1.7 input flexibility (partial).** `parse()` now takes `str | Path` and a
  `password=` that threads through `run_pipeline` → detector/extractors →
  `pdfplumber.open`. Left `pages=` for later: it needs page-index remapping through
  the detectors, extractors and cache keys, which is real work for a speculative
  feature.
- **§8 re-exports.** `run_pipeline` and `PipelineResult` are the documented
  diagnostics surface; they are now in `__all__`, alongside the error classes.

Deferred deliberately: §1.8 `ParseConfig` (its own mechanical branch), §1.9 CI, and
every §2–§5 correctness/structural item — those are behind config flags and must be
ablated before being kept on, which is blocked on the same corpus grind as Stage 7.

Full suite: 149 passed (143 + 6 new in `test_errors.py`), no regressions.

## Stage 9 — Fable review, batches 2–4 (bugs, gated features, hardening)

Continued from Stage 8. Everything here either changes no default output (config-
gated, default off) or is a deterministic correctness fix covered by unit tests, so
none of it needed a benchmark to land — and the ones that *would* move a benchmark
number are gated off precisely because they haven't cleared `scripts/ablate.py` yet.
The contract stays intact: default `docstruct.parse` output is byte-identical except
for the two deterministic bug fixes below, and the golden test pins that.

**Deterministic bug fixes (default on):**

- `_cluster_graphics` merges to a fixed point — figure regions were order-dependent
  and non-transitive (two clusters that only grew into overlap never merged).
- Proposal matching is confidence-ordered — a low-conf model box could steal the
  geometry box a higher-conf box needed.

**Config-gated, default off — each carries its `[MEASURE]` justification in
`config.py` and must clear `scripts/ablate.py` against `memory/results.md` before its
flag is flipped on:**

- Text quality: `DEDUPE_CHARS`, `DEHYPHENATE`, `NORMALIZE_TEXT` (NFKC + soft hyphen).
- Figures: `FIGURE_OVERLAP_BY_AREA` (density-independent text-overlap semantics).
- Reading order: `MULTI_COLUMN` (k-column), `BAND_SPLIT` (band-then-column — the
  middle path between the legacy splitter and the measured-worse XY-cut).
- Furniture: `STRIP_PAGE_FURNITURE` (cross-page repeated header/footer removal).
- Tables: `TABLE_TEXT_STRATEGY_FALLBACK` (borderless), `TABLE_SERIALIZATION`
  (keyvalue), `TABLE_SPLIT_ROWS`, `TABLE_SETTINGS`.
- Hierarchy: `HEADER_RANK_BY_WEIGHT` (bold as a depth signal, `is_bold` on Block).
- Containment: `LABEL_AWARE_CONTAINMENT` (the safe text-in-table subset only).
- `KEEP_REFERENCES` (emit reference chunks, excluded from indexing by default).

**Landed on by default (no scored-content change):** appendix/Roman section
numbering; the `FIGURE_CLUSTER_MAX_PRIMITIVES` cap; open-the-PDF-once perf.

**Hardening:** golden determinism tripwire (chunk hash of doc11), malformed-PDF
fuzz corpus (zero-byte / corrupt / truncated → typed error or empty Document, never
a crash or hang), GitHub Actions CI, seeded CHANGELOG.

**Deferred deliberately, with reasons:**

- §1.8 `ParseConfig` — a frozen per-parse config threaded through every module. The
  review itself calls it "its own branch, purely mechanical"; it is a sweep across
  every `config.*` read and does not belong bundled with feature work. Not started.
- §3.4 multi-page table merge, §4.3 `SectionPath` depth > 3 — build when the corpus
  needs them; designed-around, not built.
- §5.3 confidence calibration, §6.1 corpus broadening, §6.2 structure-targeted gold
  — data tasks blocked on annotation tooling and LLM quota (same blocker as Stage 7),
  not code.
- §8 PyPI README / mkdocs site, `on_page` progress callback — doc/UX work, not
  behaviour.

Full suite: 184 passed.

## Stage 10 — Measurement session: cache bug, ablation sweep, corpus broadening

The Fable batches (Stages 8–9) left ~14 features implemented but unmeasured. This
stage is about turning them into measurements, and it opened with a bug that would
have poisoned every one of those measurements.

### The ablation cache was config-blind for the new flags

`BlockCache` fingerprints config so a layout change invalidates the entry — but the
fingerprint (`_LAYOUT_CONFIG_KEYS`) predated the new flags, and the geometry proposal
cache was never config-aware at all. So an ablation toggling `DEDUPE_CHARS`,
`MULTI_COLUMN`, `STRIP_PAGE_FURNITURE`, etc. would have reused **baseline** blocks and
reported a false null on every gated feature. Caught before running the sweep.

Fix (`a1aa345`): moved `layout_config_fingerprint` + `_LAYOUT_CONFIG_KEYS` into
`cache/pdf_cache.py`, registered every new block-affecting flag, and made the geometry
proposal cache key on the fingerprint (`config_aware = True`). The model (YOLO) cache
is deliberately kept config-independent (`config_aware = False`) so the expensive
inference is reused across ablations — the whole reason the sweep is affordable.
Verified: flipping a flag changes the block + geo keys, model key stable. Chunking-only
flags (`TABLE_SPLIT_ROWS`, `KEEP_REFERENCES`) stay out of the fingerprint by design.

Lesson, now in `decisions.md`/`evaluation.md`/`architecture.md`: a config-fingerprinted
cache is only as correct as its key list; any new block-affecting flag MUST be
registered or its ablation is a false null.

### The sweep

`scripts/_sweep.sh`: baseline + 13 gated flags, each `scripts/ablate.py` on the 92-doc
/558-q v6 gold against the warm `.bench_cache` (YOLO reused, geometry+populate+chunk
recomputed per fingerprint). Smoke-tested first — 3 docs with cache 26 s, without cache
271 s (YOLO on CPU is ~90 s/doc), which is exactly why the config-aware-cache fix
matters. Running in background; winners get flipped to default-on with numbers in
`results.md`.

### Corpus broadening (roadmap #1) — unblocked

Ollama cloud (`gpt-oss:120b`, `OLLAMA_API_KEY`) verified live — quota is no longer the
blocker it was in Stage 7. `scripts/fetch_dataset_v2.py` across the six non-arXiv
domains added ~20 docs (95 → 115); several sources rate-limited or 404'd, so it
under-delivered the ~150 planned. `gen-qa` (Ollama) smoke-tested on doc100 — a Berkshire
financial report — produced clean tool-agnostic gold from raw text (real spans, real
financial-domain questions). Now generating gold for all 23 new docs into
`data/qa/benchmark_qa_v7_extra.json`; a full multi-tool re-baseline on the broadened
corpus follows once it lands.

### Still queued (gated on the running jobs)

Sweep → flip winners. gen-qa → merge gold + re-baseline. Then the remaining code work:
§1.8 `ParseConfig`, §3.4 multi-page table merge, §4.3 SectionPath depth > 3 — none can
touch core modules while the sweep's per-run subprocesses are re-importing from disk.

### Sweep outcome — environment-blocked

The sweep and the broadened-gold run were both **killed mid-flight** by the
environment (long unattended jobs do not survive here — the baseline ran ~69 min,
then the kill landed during run 2; gen-qa reached 4/23 docs). Measured facts:
one `ablate.py` run is ~69 min on 92 docs (embedding ~7,100 chunks dominates, YOLO
cached), so the 14-run sweep is ~16 h — not viable with hourly kills and a 10-min
foreground cap. A 15-doc arXiv subset runs in ~3.3 min and reproduces a high baseline
(MRR 0.910), but arXiv is exactly the corpus where most gated flags are no-ops
(`DEDUPE_CHARS` measured byte-identical). The full baseline reproduced the headline
(MRR 0.8194 ≈ 0.8203), which validates the harness and the config-aware-cache fix.

**Decision:** no flag is flipped on this evidence. All gated features stay OFF (the
honest default), `scripts/_sweep.sh` is committed for a capable machine, and effort
moves to the measurement-independent code items (§1.8, §3.4, §4.3). See `results.md`.

## Stage 11 — Measurement-independent code items (§3.4, §1.8, §4.3)

With the sweep environment-blocked, the remaining Fable items that need no benchmark
were built. No background jobs running, so core code was safe to touch.

### §3.4 Multi-page table merge (gated, off)

`merge_multipage_tables()` joins the last table on page N with the first on page N+1
when their column counts match and their x-extents align within
`MULTIPAGE_TABLE_X_TOLERANCE`, dropping a repeated header row. Runs after table
population, before furniture/containment/chunking. Registered in the cache
fingerprint (it changes block output). `MERGE_MULTIPAGE_TABLES = False`.
**Ceiling (ponytail comment in code):** 2-page merges only — a 3+-page table joins
its first two pages and leaves the rest, upgrade to a running merge if such tables
show up in the broadened corpus.

### §1.8 ParseConfig — pragmatic, not the full threaded refactor

Fable's §1.8 asks for a frozen config object threaded through every function for
thread-safety and non-mutating overrides. The full version is a sweep across every
`config.*` read — high risk for a benefit (concurrent parses with *different* configs)
that a deterministic research library rarely needs. Built the pragmatic version that
delivers the two real asks with **zero call-site rewrites**:

`config.override(**values)` — a context manager that sets module globals under a
`threading.Lock` and restores them in a `finally`, validating unknown keys.
`parse(config={...})` / `run_pipeline(config=...)` apply it for the call only, then
re-enter with `config=None` so the existing body reads the overridden globals (and the
cache fingerprint, which reads the same globals, keys correctly). No permanent global
mutation; concurrent overridden parses serialize on the lock instead of racing.
**Ceiling:** overridden parses serialize rather than running fully parallel — the
accepted trade for not rewriting the pipeline. The full frozen-dataclass version
remains a future branch if true parallel-with-different-configs is ever needed.

### §4.3 SectionPath depth > 3 — deferred (YAGNI)

Reworking `SectionPath` from `h1/h2/h3` fields to a property-backed `levels` list
changes `dataclasses.asdict` output — it would break the chunk JSON format and the
golden test — for a capability the arXiv corpus never exercises (headings rarely go
past 3 levels). Fable itself says "do this when the corpus needs it, not before."
Deferred; new code already keeps the numbering-depth clamp at `HEADER_LEVELS` so the
cap does not spread.

### §8 on_page progress callback

`parse(on_page=fn)` / `run_pipeline(on_page=fn)` calls `fn(page_index, total)` per
page during the fusion loop, for progress reporting on long documents. Threads
through the config-override re-entry too.

## Stage 12 — Literature sweep, metric audit, paper draft (2026-08-05)

No pipeline code changed. This stage is about where the project stands against
published work, and what has to be true before any of it can be submitted.

**Literature sweep.** Seeded from `pdf_parsing_papers.html`, extended by search.
Four adjacent literatures, only one of which is our competition: parser fidelity
(OmniDocBench, READoc, Docling/MinerU/Marker), layout datasets (DocLayNet,
PubLayNet, DocBank, PubTables-1M), chunking evaluation on plain text (Chroma TR,
LumberChunker, the 2025–26 systematic studies), and end-to-end parse×chunk×RAG —
where DocStruct actually lives. Nearest published neighbours: El Bachyr et al.
(ICSE-SEIP 2026, `arXiv:2604.12047`) and OHR-Bench (ICCV 2025). Written up in
`memory/related-work.md`, including a table of the axes where competitors beat us.

**The gap we can own.** Nobody evaluates a *deterministic layout-aware* chunker
against generic splitters with the embedder and retriever held fixed on public
PDFs. El Bachyr et al. vary six parsers × six chunkers × four retrievers on
FinanceBench and have **no structure-aware chunker in the grid**; the chunking
literature runs on plain text with no layout at all. Also unreported anywhere:
coverage/duplication (what the chunker silently drops) and determinism.

**Metric audit** (`memory/metrics-justification.md`). The retrieval layer is fully
standard and matches the closest competitor one-for-one (MRR, nDCG@k, Recall@k,
Hit@1 — which should be *renamed* Precision@1, the field's name for it). The cost
layer is homemade: `MRR/1k context words` is our independent reinvention of
Chroma's token-level **IoU**, and should be demoted in favour of the citable
version plus **Precision_Ω** (precision under an oracle retriever — it isolates the
chunker from the retriever, exactly our confound). Coverage/duplication stay, framed
as the chunker analogue of READoc's vocabulary F1. Our paired bootstrap is a genuine
methodological edge: `arXiv:2604.12047` reports point estimates only.

**Dataset migration** (`memory/benchmark-datasets.md`). Our gold is LLM-authored,
not public, and arXiv-heavy — three separate attack surfaces. FinanceBench is the
fix: 150 human-annotated questions over 84 born-digital SEC filings, CC-BY-NC-4.0,
verbatim evidence text + page number, table-heavy, non-arXiv, and it is the corpus
our closest competitor used. `scripts/fetch_financebench.py` (stdlib only) fetches
the PDFs and rewrites the gold into our QA schema; **smoke-tested on 2 documents:
7 gold rows, span chars 173–2874, mean 1186**.

That mean is the catch and the one real design consequence: FinanceBench evidence
is a *page region*, not a sentence span, so `relevance.py`'s containment rule
cannot score it — a 500-word chunk will never contain a 6k-char region. The
benchmark needs a `--relevance page|span|token` switch before the full run: page
for comparability with `arXiv:2604.12047`, token for comparability with Chroma.

**Paper draft.** `paper/main.tex` + `paper/refs.bib`, plain `article` class (venue
undecided). Carries the v6 numbers, the ablation table, the negative results
(XY-cut lost; the v5→v6 gold artefact that reversed the vision-model conclusion),
and an explicit limitations section listing every axis where we lose. `\todo{}`
marks the open work; `refs.bib` has a header naming the entries whose author lists
are still unverified — do not submit on those.

**Environment note:** the project `.venv` is absent from the working directory;
only the system Python is on PATH. Recreate before any test or benchmark run.

## Stage 13 — FinanceBench on CPU: what the smoke runs found (2026-08-06)

Environment rebuilt first: the project `.venv`, `weights/yolov8m-doclaynet.pt`
(52 MB, `hantian/yolo-doclaynet`) and the whole of `data/raw-pdfs/` had not
survived the directory move. Venv and weights are back; **the internal corpus is
still missing** and needs `scripts/fetch_dataset_v2.py` before v6 can be reproduced.

**`--relevance span|region` (`relevance.py`, `benchmark.py`, `cli.py`).** Public
human-annotated gold marks a *block*, not a sentence. The assumption going in was
that containment would score ~0 on FinanceBench for everyone; that was wrong, and
the truth is worse. Measured over all 189 evidence regions (median 167 words), the
share each tool is structurally too small to contain: pymupdf4llm 3%, docstruct
11%, langchain 68%, unstructured 74%. Containment fails *in proportion to how small
a tool chunks*, so the default rule would have handed DocStruct a large unearned
win on a leaderboard that looked entirely plausible. `region` mode scores by
Szymkiewicz–Simpson overlap coefficient (normalise by the smaller set), so
containment either way scores 1.0.

The first implementation of that mode was a **no-op** — it reused span mode's own
token-overlap ratio with a stricter threshold. That ratio is capped by the very
size mismatch it is meant to tolerate, so no threshold could fix it; the unit test
caught it. `RELEVANCE_REGION_MIN_OVERLAP = 0.7` remains a guess, marked unvalidated.

**All five adapters verified on a 15-page arXiv PDF.** `unstructured` needed
`pip install unstructured-inference` — `unstructured[pdf]` does not pull it in this
resolution and `partition_pdf` imports it at module load even under
`strategy="fast"`. **Not yet added to `pyproject.toml`'s `benchmark-heavy` extra**;
the Colab run will hit the same failure until it is. Measured chunk sizes
(unstructured 101 w, langchain 99 w, pymupdf4llm 404 w) track the corpus means used
in the fairness calculation above, which is a useful independent check on it.

**The headline finding.** On `3M_2018_10K` (160 pages), hybrid vs geometry-only:

|               | chunks | mean  | table chunks  | time                  |
| ------------- | ------ | ----- | ------------- | --------------------- |
| docstruct     | 384    | 397 w | **122** | 367.7 s (2.30 s/page) |
| docstruct_geo | 169    | 529 w | **4**   | 168.5 s (1.05 s/page) |

**30× more tables.** SEC tables are borderless and `find_tables()` is ruled-line
based. arXiv papers rule their tables, so an arXiv-only evaluation has been
systematically under-selling the vision detector: on arXiv it is worth +0.044 MRR,
here it is the difference between representing the document and not. This is the
strongest single argument for the two-detector design the project has produced, and
it arrived from changing the corpus, not the code — which is the same lesson the
XY-cut result taught.

Also corrects the stale `~90 s/doc` YOLO figure in `measurement-environment.md`:
measured 2.30 s/page (~35 s on a 15-page paper) with ultralytics 8.4.115.

## Stage 14 — OHR-Bench investigated; it is the corpus (2026-08-06)

The internal scraper under-delivered twice (40, then 68 of a planned ~150) with 82
dead sources, and it carries a real bug: it dedupes against the committed manifest
rather than the disk, so a wiped `data/raw-pdfs/` can never rebuild. Rather than
keep repairing it, went back to the dataset survey and actually downloaded the
candidate instead of reading its abstract.

**OHR-Bench is much more than the survey credited.** Three artefacts: 1,261 PDFs,
a v1 parquet carrying 5,039 QA, a v2 parquet carrying human-verified `gt_text` for
all 8,561 pages, and a retrieval bundle that includes MinerU and Qwen2.5-VL parses
of the same pages. QA lives **only** in v1; v2 has no `qas` column.

Filtered to what we can actually use — has QA, multi-page domain, born-digital —
it is **95 documents, 3,787 pages, 3,558 QA across law (60), manual (15), finance
(10), academic (10)**, and **all 95 are born-digital**. Law and manual are exactly
the domains the scraper has never managed to deliver.

The property that decides it: **evidence is span-level, median 25 words**, only 1.3%
larger than LangChain's mean chunk. So `--relevance span` is fair here, with none of
the size bias that made `region` mode mandatory on FinanceBench — and there are 24×
more questions. `evidence_source` is typed (text 2,666 / table 847 / equation 45),
so the 24% table slice measures table handling directly for the first time.

Corpus set is now OHR-Bench (primary), FinanceBench (head-to-head with
`arXiv:2604.12047`), internal arXiv (ablations). Three provenances, which is more
than either closest competitor reports.

Also this session: `openai` provider added for gold generation, defaulting to
gpt-4.1 rather than gpt-5 because that family accepts only temperature 1 and gold is
generated at 0 for reproducibility. On a like-for-like single document gpt-4.1 kept
2 of 6 pairs against gpt-oss:120b's 3 of 6 — **no quality argument for switching
generators**, only a speed one.

## Stage 15 — page relevance, seven baselines, and a finding about relevance itself (2026-08-06)

`--relevance page` shipped (see Stage 14 for why OHR-Bench needs it). Adapters now
emit the pages each chunk drew from; `_pages_of()` normalises the fact that
Unstructured and Docling count pages from 1 while everything else counts from 0, and
LangChain/LlamaIndex recover page spans by character offset because they concatenate
before splitting. The benchmark **aborts** if an adapter reports no pages rather than
scoring it zero — a silent zero reads as a result.

**The finding, from the 3-doc page-mode smoke (not a result, but a real signal):**

| tool          | MRR             | chunks | mean  |
| ------------- | --------------- | ------ | ----- |
| unstructured  | **0.817** | 397    | 84 w  |
| docstruct     | 0.598           | 154    | 290 w |
| pymupdf4llm   | 0.595           | 66     | 484 w |
| llamaindex    | 0.572           | 140    | 99 w  |
| langchain     | 0.544           | 251    | 57 w  |
| docstruct_geo | 0.343           | 96     | 333 w |

The prediction going in was that page mode would favour `pymupdf4llm`, which emits
one chunk per page. Wrong: **it favours small chunks.** Unstructured wins by 0.22 MRR
with the smallest chunks in the field — more, tighter chunks each carry a clean page
label and match a specific question better, so the top-5 lands on the evidence page
more often.

So the generalisation is bigger than "one relevance rule per corpus":

> **No relevance rule is neutral with respect to chunk size.** `span` rewards large
> chunks, `page` rewards small ones, `region` was built to be size-tolerant and is
> the only one with a defensible claim to neutrality — and its threshold is still
> unvalidated.

That is a methodological contribution in its own right, and it means no single mode
can carry a claim. Report all three and show whether the ranking survives; if
DocStruct wins only under `span`, that is uncomfortable and has to be said.

Also visible: docstruct 0.598 vs docstruct_geo 0.343, i.e. the vision detector worth
**+0.255 MRR** here against +0.044 on arXiv — consistent with the 122-vs-4 table
result from Stage 13.

**Baselines now seven** (docstruct, docstruct_geo, langchain, pymupdf4llm,
unstructured, llamaindex, llamaindex_semantic) plus docling. `llamaindex_semantic`
is the semantic-chunking baseline the comparison was missing, and it is handed
`config.EMBEDDING_MODEL` so the contest stays about where boundaries land rather than
who embeds better. **docling has still never run**: locally it dies with
`InvalidCxxCompiler` (no MSVC) and `std::bad_alloc`, both Windows/CPU problems, so
Colab is its first real test.

Two process failures worth recording. A LangChain adapter edit **silently failed to
apply** and was committed with a message claiming it worked; the page-mode guard
caught it at runtime, which is exactly why the guard exists. And the golden
determinism test was pinned to a *filename* — the corpus rebuild reassigns
`docN.pdf` sequentially, so it had silently repointed at a different paper and its
failure read like a chunking regression. It now pins its input by sha256.

---

## Stage 16 — pymupdf4llm was also OCRing born-digital pages (2026-08-07)

The same defect as docling in Stage 15's fix, in a different tool, found by reading
the OHR-Bench Colab log rather than by any test. `pymupdf4llm.to_markdown` routes
through its layout path, which defaults to `use_ocr=OCRMode.SELECT_KEEP_OLD`: an
ONNX classifier (`ocr_decision_model.onnx`, probability threshold 0.93) scores every
page, and flagged pages are re-derived by RapidOCR. Nothing in our adapter asked for
this.

Measured on `doc1.pdf` locally:

|                   | pages | chars  | wall   |
| ----------------- | ----- | ------ | ------ |
| `use_ocr=False` | 14    | 75,953 | 9.7 s  |
| default           | 14    | 72,425 | 13.1 s |

OCR was **35% slower and lost 3,528 characters**. It did not fill a gap; it replaced
a good text layer with a worse transcription. On Colab with RapidOCR the cost is far
worse — `AES_2022_10K` spent 270.6 s with 24 of 116 pages OCR'd, against 89.3 s for
langchain on the same document.

The audit script (below) shows why the classifier fires: the page it flagged in
doc1 already carried 3,182 characters with 3 replacement characters. It is tuned to
be eager, which is right for a general-purpose tool and wrong for this comparison.

**Only pymupdf4llm's numbers are affected.** The tools queued behind it in that run
share no code path — `unstructured` partitions with `strategy="fast"` (pdfminer text
layer), and both llamaindex variants read through pdfplumber. Adapters are
independent and the benchmark caches per tool, so pymupdf4llm re-runs alone.

### The verdicts are worth keeping, so they are now recorded

Disabling OCR throws away a signal that is useful precisely because it is not ours:
a tool-agnostic, per-page estimate of how extractable a page's text is.
`scripts/ocr_audit.py` runs the classifier alone — no OCR engine is invoked — and
writes `reports/ocr_audit.json` with per-page `needs_ocr`, `ocr_spans`,
`chars_total`, `chars_bad`, `img_area`, `txt_area`, plus a corpus-level
`flagged_frac`.

That last number is the point. The paper asserts "born-digital only" as a scope
limit; `flagged_frac` is the first thing in this repo that can put evidence behind
it, from a third-party model with no stake in the result. On the first three docs of
`data/raw-pdfs` it is 4/47 pages (0.085).

---

## Stage 17 — the relevance rule decides the winner (2026-08-11/12)

The OHR-Bench Colab session finished all three relevance modes. The three runs
share **identical chunks** — `n_chunks` and `mean_chunk_words` are equal across
modes, because chunking came from the warm cache and only scoring changed. So the
relevance rule is the sole variable, and the result is the cleanest experiment this
project has run.

| tool                | `page`               | `span`               | `region`             |
| ------------------- | ---------------------- | ---------------------- | ---------------------- |
| docstruct           | 0.6004 (6th)           | **0.7059 (1st)** | **0.6657 (1st)** |
| docstruct_geo       | 0.4703 (7th)           | 0.7047                 | 0.6567                 |
| pymupdf4llm         | 0.6684                 | 0.6992                 | 0.6040                 |
| unstructured        | **0.7950 (1st)** | 0.6539                 | 0.6006                 |
| langchain           | 0.7562                 | 0.6406                 | 0.6029                 |
| llamaindex          | 0.7294                 | 0.6483                 | 0.5887                 |
| llamaindex_semantic | 0.6515                 | 0.6540                 | 0.5749                 |

**First becomes fifth and sixth becomes first, on identical chunks.** Stated
precisely: under `region` DocStruct beats all five external tools significantly;
under `span` it beats four of five (`pymupdf4llm` +0.0067, p=0.23, inside the
noise); under `page` it loses to four of five. Full write-up, including why each
rule is size-biased and how to report it, is now `memory/relevance-modes.md`.

The premise that sent us to `page` in the first place was wrong. "Only 1.5% of
OHR-Bench spans appear verbatim in raw PDF text" compared spans to the corpus's
normalised `gt_text`, not to what `is_relevant` actually applies.
`scripts/gold_reachability.py` measures the real rule: **80.2% span-reachable**
(text 95.5%, table 35.7%, equation 8.9%). `span` was always fair here.

**The uncomfortable finding.** `docstruct` vs `docstruct_geo` is +0.0012 under
`span` (p=0.80) and +0.0090 under `region` (p=0.12) — the model detector, the GPU
requirement, the largest cost in the pipeline, buys **nothing measurable on the two
modes we win**. Its +0.1305 under `page` is an artefact: geometry-only emits 5,810
chunks against hybrid's 9,080 and page mode rewards chunk count. Under `region`
geometry-only is actually ahead on table questions (0.3868 vs 0.3655). Recorded in
`decisions.md` as open, not as a verdict — FinanceBench is the corpus built to test
it and has not run.

**Slices** (`scripts/slice_results.py`, joining `per_question` to gold on
`(source_doc, question)`, no re-run needed): academic is our **weakest** domain in
every mode (`span` 0.4526 against unstructured's 0.5151, 5th of 7) — we win overall
by winning law and manual. Table MRR is 0.19–0.31 for every tool, which reads as a
ceiling effect given 35.7% table reachability rather than as everyone being bad at
tables. Back matter costs us 0.084 MRR from first fifth to last, against
unstructured's 0.003 — real, and far smaller than any leaderboard gap.

The 2026-08-11 `page` run reproduces the 2026-08-07 one tool-for-tool across MRR,
NDCG, Recall, Hit@1 and chunk counts, on a different machine. The older root-level
`ohr_report.md` / `ohr_results.json` were strictly redundant and are deleted.

### Also this session

`gold_reachability.py` learned to detect its own circularity. Run on FinanceBench
it returns span 100.0% / region 98.4% / median overlap 1.000 — not an easy corpus
but a question that answers itself, since both rules normalise by the gold and
FinanceBench gold **is** a page region (measured: 69% of its page). It now reports
the gold's median share of its page and refuses to let those rows stand as evidence
above 20%; OHR-Bench measures 9%. One row survives: only **28.0%** of FinanceBench
evidence appears verbatim in pdfplumber's text for its own annotated page.

FinanceBench is now fetched in full — 84 PDFs, 189 evidence rows — after adding
backoff for GitHub raw tearing the socket down eight files into the run.

Corpus breadth beyond arXiv moved to Europe PMC (`scripts/fetch_pmc.py`) after
OpenAlex's anonymous pool throttled to a standstill (25 min wall, 0.2 s CPU, all of
it sleeping in a 429 backoff). PMC serves a rendered PDF *and* `fullTextXML` — the
publisher's JATS, carrying the real section hierarchy, verified on the smoke at
19–24 nested titled sections plus `table-wrap` and `fig` elements per article. That
is gold which predates the benchmark, and the only route to scoring section paths
as a metric rather than a claim. IEEE Access is not reachable this way, so IEEEtran
two-column remains a gap.

---

## Stage 18 — an 18-page paper takes 8 minutes (2026-08-12)

Found by accident: two section-scorer runs made zero progress because each spent
its whole life inside one document. `natcomm__PMC12855844.pdf`, **18 pages**, takes
**475 s** geometry-only. The next document takes 14.3 s.

The document carries **422,340 vector primitives** against a typical 5,763, with
**134,164 on one page** — a Nature Communications figure page. Stage breakdown:

| stage                    | time    |
| ------------------------ | ------- |
| `detect`               | 362.5 s |
| `fuse` + reading order | 0.0 s   |
| `populate_text`        | 271.4 s |
| `populate_tables`      | 1.7 s   |

**Two separate costs, and one of them is pure waste.** `detect_page` collects
`images + curves + rects + lines`, finds the count over `FIGURE_CLUSTER_MAX_PRIMITIVES`
(5,000), and discards the lot. The cap does its job — it exists to stop the O(n²)
fixed-point clustering hanging — but it fires *after* pdfplumber has materialised
the objects, measured at **53.1 s for one page**. We pay full price to learn we
should have skipped.

The second is `populate_text`: 216 blocks × `page.crop()`, and pdfplumber's crop
filters every object on the page, so each block pays against 134k objects.

**A measurement caveat worth keeping.** The first timing pass said pdfplumber was
fast (`extract_words` 1.0 s, `find_tables` 1.9 s) and pointed the finger at our
code. Wrong: those numbers were taken after a `len(page.curves)` line had already
warmed pdfplumber's lazy object cache. Cold, the same `detect_page` is 57.7 s of
which 53.1 s is the parse. Any per-stage timing on pdfplumber has to run on a
freshly opened page or it attributes the parse to whoever touched it first.

Candidate fixes, neither applied — both are parse-path changes and want their own
measurement plus an ablation before they land:

1. Decide to skip figure clustering from a cheap proxy (content-stream size) *before*
   touching `page.curves`, instead of after.
2. `populate_text` could crop from a page filtered to chars once per page, so 216
   crops do not each filter 134k vector objects.

Neither is on the retrieval path's critical list, but both are on `parse()`, so a
user with a figure-heavy paper pays this today. The arXiv corpus never contained a
document like this — the same blind spot corpus broadening exists to close, showing
up as a performance bug rather than a quality one.

---

## Stage 19 — FinanceBench is not a retrieval benchmark for us (2026-08-13)

The Colab smoke returned `MRR=0.0` for both tools on two documents, 7 questions.
Not a bug, and not the chunkers.

**The scoring rule is fine.** A relevant chunk exists: best region overlap against
langchain's chunks is 0.990 and 1.000, well over the 0.7 threshold.

**The retrieval never reaches it.** Rank of the first relevant chunk, hybrid RRF
over dense + BM25, five questions across `3M_2018_10K` (729 chunks) and
`3M_2022_10K` (1,176 chunks):

| embedder               | ranks                            | recall@5 | recall@50 | recall@100 | MRR@5  |
| ---------------------- | -------------------------------- | -------- | --------- | ---------- | ------ |
| all-MiniLM-L6-v2       | 81, 83, 163, 239, 299, 299, 299  | 0/5      | 0/5       | 2/5        | 0.0000 |
| BAAI/bge-small-en-v1.5 | 63, 146, 173, 173, 173, 181, 222 | 0/5      | 0/5       | 1/5        | 0.0000 |
| intfloat/e5-small-v2   | 42, 62, 128, 128, 128, 175, 252  | 0/5      | 1/5       | 2/5        | 0.0000 |

Chunking was done once and every embedder scored on the identical chunk set, so
the embedder is the only variable. A stronger one moves the best rank from 81 to
42 and changes nothing: **top-5 is unreachable under all three.**

Why this corpus behaves unlike OHR-Bench, whose questions quote distinctive
phrases: FinanceBench questions are analyst prompts ("Assume that you are a public
equities analyst...") with almost no lexical overlap with the evidence; the
evidence is a numeric financial table, which small dense encoders embed poorly;
and a 10-K yields 729-1,176 chunks, so the target is one in a thousand.

**Decision: FinanceBench is not run as a retrieval leaderboard.** Every tool would
score ~0, which discriminates nothing -- and the whole point of holding the
embedder fixed is to isolate chunking. Reporting a table of zeros would be worse
than reporting nothing, because it reads as a chunking result.

It keeps three uses, all of which it has already delivered or can:

1. **Parse fidelity** — only 28.0% of its evidence appears verbatim in pdfplumber's
   text for its own annotated page (Stage 17), measured before any tool runs.
2. **Borderless-table detection** — 122 detected tables against pdfplumber's 4 on
   `3M_2018_10K`. This is the corpus where the model detector should pay for itself,
   and that can be measured without a retrieval leaderboard.
3. **A methodological point worth stating**: `arXiv:2604.12047` reports MRR
   0.700-0.844 on this corpus. Our protocol reaches 0.0 on the same PDFs, which
   makes the "not comparable -- different retrievers, page-level gold" caveat in
   `related-work.md` concrete rather than hedged.

The notebook gates the run behind `RUN_FINANCEBENCH = False` rather than deleting
it, so the measurement can be repeated if the retrieval side ever changes.

---

## Stage 20 -- section-boundary agreement: the first metric we win outright (2026-08-13)

The Colab section run came back (`docstruct_results (1).zip`, now unpacked into
`reports/`). Seven tools, PMC papers, scored against the publisher's own JATS section
boundaries. Pk and WindowDiff are *error* rates -- lower is better.

| Tool                          | WindowDiff       | Pk               | Straddle | Mean chunks | Docs | Errors | Seconds |
| ----------------------------- | ---------------- | ---------------- | -------- | ----------- | ---- | ------ | ------- |
| docstruct_geo**(ours)** | **0.4362** | **0.3525** | 0.527    | 25.5        | 24   | 0      | 132.5   |
| pymupdf4llm                   | 0.4928           | 0.4661           | 0.6005   | 15.9        | 24   | 0      | 253.0   |
| docstruct**(ours)**     | 0.4934           | 0.3641           | 0.4484   | 35.4        | 24   | 0      | 312.0   |
| llamaindex_semantic           | 0.5334           | 0.5134           | 0.2496   | 24.7        | 24   | 0      | 273.3   |
| llamaindex                    | 0.6959           | 0.5938           | 0.3828   | 37.9        | 24   | 0      | 115.0   |
| langchain                     | 0.8821           | 0.6183           | 0.2227   | 73.9        | 24   | 0      | 117.7   |
| unstructured                  | 0.8839           | 0.5974           | 0.1924   | 92.4        | 18   | 6      | 91.3    |

**What is new here.** Every external number so far has been retrieval, which means it
is entangled with an embedder and a relevance rule -- and Stage 17 showed the ranking
inverts when that rule changes. This metric touches neither. It compares boundaries to
boundaries against gold a publisher wrote, for a purpose that has nothing to do with
this benchmark. It is the most tool-agnostic gold in the project.

**We are 1st on both metrics, and the two of ours disagree in a readable way.**
`docstruct_geo` (geometry only, no model detector) wins WindowDiff; hybrid `docstruct`
wins nothing but is close on Pk and is 2.4x slower (312 s vs 132 s). That is the third
corpus in a row where the model detector does not pay for itself -- consistent with
OHR-Bench's +0.0012 span / +0.0090 region. Three corpora agreeing is no longer a
null result that can be waved off as corpus-specific.

**Chunk count is the confound, and it cuts against the naive reading.** langchain and
unstructured emit 74 and 92 chunks against a gold that averages ~21 sections, so they
are penalised hard by WindowDiff (which counts boundaries per window) while scoring a
*low* straddle rate -- of course, since tiny chunks rarely span a boundary. Pk forgives
over-segmentation and their Pk is still 0.59-0.62. Both metrics have to be read
together or the table lies in one direction or the other; this is the same size-neutrality
problem as the relevance modes, in a new coat.

**Straddle rate is not an error term.** 57.4% of gold sections are shorter than
`MIN_CHUNK_TOKENS`, so merging them is the design working. It bounds how meaningful a
per-chunk section *label* can be, nothing more. Our 0.527 against pymupdf4llm's 0.60 is
not a win to claim.

**The caveat that keeps this off the headline table today: 24 documents, not 126.**
The Colab session had only 24 PMC PDFs on disk when `score_sections.py` ran, so the
scores cover a subset. `reports/section_reachability.json` (126 docs, 3,144 sections,
84.5% body ceiling) is the full-corpus ceiling; the 24-doc ceiling is 86.9% and now
sits in `reports/section_reachability_colab24.json`. The two files are not the same
population. `notebooks/pmc_sections_colab.ipynb` re-runs the table on the whole corpus
and asserts the count before spending the GPU time.

**FinanceBench still has not run as a retrieval leaderboard**, and Stage 19 is why. The
zip's name is misleading -- it contains no FinanceBench output at all.

**Why it was 24 documents, found 2026-08-15.** Not NCBI throttling. `fetch_pmc.py` built
its "already have" set from `reports/pmc_manifest.json`, which is committed -- so a fresh
Colab clone claimed to own 133 papers it did not have a byte of, took the `fname in have`
branch on every search hit, counted each one toward the per-journal quota *without
downloading*, and exited reporting success having fetched nothing. The only PDFs present
were the handful cached on Drive from earlier sessions.

The script's own docstring already promised the right behaviour -- "re-running skips what
is already **on disk**" -- so this was a bug against its documented contract, not a design
choice. `prune_to_disk()` now drops manifest entries whose PDF *or* XML is missing before
the set is built; disk is the only authority. Five tests, and a fresh-clone smoke against
the live API: 133-entry manifest, empty `data/pmc/`, one paper requested, one PDF + one XML
downloaded, manifest rewritten to 1 entry.

**This is the second time this exact class has bitten** -- `fetch_dataset_v2.py` dedupes
the internal arXiv corpus against its committed manifest the same way, which is why 27 of
that gold's documents are missing on disk and will not re-download (to-do item 7). A
committed manifest is a record of what was once fetched, never evidence of what is present.
Both failures were silent and both produced a smaller corpus that looked like a complete
run.

---

## Stage 21 -- both GPU jobs landed, and neither result moved (2026-08-16)

One Colab session, ~4 h, `notebooks/pmc_sections_colab.ipynb`. Two open measurement
questions, both now closed. The headline is that **nothing changed**, which is the
outcome that was worth paying for.

### 1. Section boundaries: 24 documents became 134, and the table held

The `fetch_pmc.py` manifest fix (Stage 20 addendum) did what it was supposed to --
the corpus went from 29 paired documents to the full set.

| Tool                          | WindowDiff       | Pk               | Straddle | Mean chunks | Docs         | Errors       |
| ----------------------------- | ---------------- | ---------------- | -------- | ----------- | ------------ | ------------ |
| docstruct_geo**(ours)** | **0.4226** | **0.3418** | 0.5129   | 26.8        | 134          | 0            |
| pymupdf4llm                   | 0.4800           | 0.4490           | 0.5734   | 17.7        | 134          | 0            |
| docstruct**(ours)**     | 0.4818           | 0.3531           | 0.4385   | 37.5        | 134          | 0            |
| llamaindex_semantic           | 0.5337           | 0.5128           | 0.1889   | 29.1        | 134          | 0            |
| llamaindex                    | 0.6952           | 0.5979           | 0.3660   | 42.7        | 134          | 0            |
| langchain                     | 0.8787           | 0.6200           | 0.2202   | 85.6        | 134          | 0            |
| unstructured                  | 0.8933           | 0.6025           | 0.1820   | 106.9       | **99** | **35** |

Against the 24-document run: order identical, every value within 0.02. WindowDiff
0.4362 -> 0.4226, Pk 0.3525 -> 0.3418. A 5.6x larger corpus that reproduces the small
one is the cheapest kind of evidence that the metric is not noise, and it is the reason
this table can now go in the paper as a headline rather than an appendix curiosity.

Reachability: 138 documents with gold, 3,381 sections, 84.7% body ceiling -- and 134 of
those 138 scored, the four dropped by the <50%-locatable rule. **The ceiling and the
score finally describe the same population**, which was the specific defect of the last
run (24 scored against a 126-document ceiling file). `section_reachability_colab24.json`
is deleted; it existed only to keep those two populations apart.

**One number in that table is not on the same population as the rest.** unstructured
errored on 35 of 134 documents (26%) and its row covers 99. The rate is unchanged from
the small run (6 of 24, 25%), so it is systematic rather than a session accident. Its
row needs that N in the caption, and the failure itself is worth a sentence -- a 26%
hard-failure rate on born-digital PMC PDFs is a result about unstructured, not a
footnote about our harness.

### 2. The region threshold: swept, and the ranking does not move

`RELEVANCE_REGION_MIN_OVERLAP = 0.7` was `# unvalidated` and one of the paper's two
headline wins rested on it. Swept on OHR-Bench (not FinanceBench -- Stage 19), 3,558
questions, offline re-scoring of one run's dumped overlaps so chunking is identical at
every threshold.

**The dumping run reproduces the cited 2026-08-11 leaderboard: max MRR drift 0.0002,
identical chunk counts for all seven tools.** That check was the precondition -- a dump
that disagreed with the published numbers would have been describing a different run,
and the sweep over it would have looked exactly as convincing while meaning nothing.

MRR by threshold:

| tool                | 0.1              | 0.3              | 0.5              | 0.7              | 0.9              | 1.0              |
| ------------------- | ---------------- | ---------------- | ---------------- | ---------------- | ---------------- | ---------------- |
| docstruct           | 0.9590           | 0.8803           | 0.7888           | **0.6659** | **0.5275** | **0.3890** |
| docstruct_geo       | **0.9666** | **0.8926** | **0.7995** | 0.6567           | 0.5076           | 0.3704           |
| pymupdf4llm         | 0.9455           | 0.8543           | 0.7468           | 0.6040           | 0.4821           | 0.3263           |
| llamaindex_semantic | 0.9617           | 0.8661           | 0.7400           | 0.5747           | 0.4297           | 0.3098           |
| unstructured        | 0.9365           | 0.8339           | 0.7213           | 0.6008           | 0.3911           | 0.2127           |
| llamaindex          | 0.9463           | 0.8407           | 0.7263           | 0.5885           | 0.4604           | 0.3401           |
| langchain           | 0.9357           | 0.8137           | 0.7111           | 0.6031           | 0.4662           | 0.3370           |

**A DocStruct variant is 1st at all ten thresholds, and the two of them hold both top
places at all ten.** Margin over the best external tool: +0.045 to +0.062 across
0.4-1.0. The region result does not depend on the constant, which is the claim the
sweep existed to test, and `config.py` now carries the measurement instead of the
`# unvalidated` marker (hard rule 5).

**Read two things honestly before quoting this.**

First, **0.7 is where our margin peaks** (+0.0619). We did not choose it that way -- it
predates the sweep by months -- but a reviewer will check, so the paper says it rather
than waiting to be asked. The defence is that the margin is +0.045 or better everywhere
from 0.4 up, so the peak is a bump on a plateau, not a cliff we are standing on.

Second, **the low end is uninformative, not favourable**. At 0.0 every chunk counts as
relevant and MRR is 1.0 by definition, so the convergence at 0.1 (all seven tools inside
0.03) is that definition asserting itself. A metric climbing as the threshold falls is
not evidence for a low threshold.

**The field below us reorders constantly** -- llamaindex_semantic runs 2nd at 0.1 and
7th at 0.7; unstructured 4th at 0.6 and 7th at 1.0. So the *leaderboard* is
threshold-sensitive even though *our position* is not. Anyone reporting a region
ranking of the field owes that caveat; this is the relevance-mode lesson
(`relevance-modes.md`) one level down, and it now has its own measurement.

**Small rehabilitation of the model detector.** The variants cross over between 0.5 and
0.6: geometry-only wins the loose half, hybrid wins the strict half (+0.0092 at 0.7).
Still not significant, still tiny, and still against three corpora that found nothing --
but it is the first sign the detector does something at all under a strict rule, and it
is the direction a table-heavy corpus would predict.

### Where that leaves the paper

Compute is done. Every headline the draft needs is now measured, and the remaining work
is that `paper/main.tex` is dated 2026-08-05, mentions OHR-Bench once, and still lists
FinanceBench as the planned external corpus. Sections 4 and 5 are rewrites, not edits.

---

## Stage 22 -- building the README visual found two real defects (2026-08-16)

`scripts/make_readme_gif.py` walks one page through `run_pipeline()` and draws what
comes back. Drawing the actual output, rather than a diagram of the intended output,
surfaced two bugs that a green test suite and every leaderboard had missed.

### 1. Full-width blocks are extracted across the column gutter

On `data/raw-pdfs/doc1.pdf` page 0, a block at `y0=332, x0=64, width=494` -- the full
page width, over a two-column body -- carries the text:

```
bacyroresussminugltitphlee vexisiisotinnagnVdilTanagnudagLeL...
```

That is "abstract"/"scaling..." and its right-column neighbour interleaved character by
character. A block whose bbox spans both columns has its text populated without column
awareness, so extraction walks across the gutter and welds the two columns together.

This is **the exact failure the paper's introduction attributes to naive parsers**,
occurring inside DocStruct. It reaches the output: the affected block is classified
`header`, so the garbage becomes a `SectionPath` level, and 2 of 76 chunks on that
document carry a section path that fails a vowel-ratio sanity check.

Impact is narrow but the class is not: it fires wherever fusion emits a full-width
block over a multi-column region, which is exactly where a unilateral model detection
is most likely. It also partly explains why section *labels* are less trustworthy than
section *boundaries* -- and boundaries are what the PMC metric scores, which is why
that result is unaffected.

### 2. Full-width elements above columns are ordered after them

Same page, reading order: `1 Abstract, 2 body, 3 sidebar, 4 Introduction, 5, 6, then 7 = the paper title, 8 = the author block`. The title is at `y0=97`, above everything
else on the page, and comes out seventh.

The column-aware sweep assigns full-width elements to a column band and reads bands in
order, so anything spanning the page -- title, author block, a full-width figure --
sorts after the column it was assigned to instead of before both. Body pages are
unaffected (verified on page 1: left column top-to-bottom, then right, correctly), so
this is a title-page and section-break defect rather than a general one.

### Neither is fixed here

Repo rule 1: a change to reading order or extraction is worthless until it has been run
through `scripts/ablate.py` against the numbers in `memory/results.md`. Both are logged
in `to-do.md` with the reproduction. Recording them is also the honest option --
the README now names both defects rather than shipping a demo that hides them.

The demo uses page 1 (a body page) because that is the representative case, and says so.

---

## Stage 23 — determinism, finally measured (2026-08-16)

The contract's first line — *same PDF in, same chunks out* — had one unit test behind
it: `test_parse_is_deterministic`, one PDF, parsed twice, **in one process**. That
cannot observe anything that varies across a process boundary, which is where
non-determinism actually comes from: hash seeds, iteration order over addresses,
thread scheduling, a model's kernel selection.

`scripts/verify_determinism.py` parses every document in a **fresh subprocess** and
hashes the whole chunk structure — id, type, page, reading order, section path, and a
digest of the content. Two runs agree only if every chunk matches on all of them.

**Result, OHR-Bench, geometry-only, 2 runs:**

|                                             |                                                      |
| ------------------------------------------- | ---------------------------------------------------- |
| documents scored                            | **95 of 95**                                   |
| byte-identical across independent processes | **95 (100.0%)**                                |
| differing                                   | **0**                                          |
| chunks per run                              | 5,810                                                |
| wall time                                   | 6,810 s for 92 docs + a 4h-cap re-run for the last 3 |

**This is now a table row no LLM- or embedding-based chunker can fill**, and it is
cheap to re-verify. It also closes the largest hole in the paper: a contract asserted
in the abstract with no experiment behind it.

**Three documents timed out at the 30-minute-per-parse cap**, all dense financial
filings: `JPMORGAN_2022Q2_10Q` (197 pages), `JPMORGAN_2023Q2_10Q` (217), and
`VERIZON_2021_10K` (120), against a corpus median of 18 pages. Page count is not the
whole story — the corpus's largest document, at 382 pages, parsed fine. It is table
density, which matches Stage 18: the cost is in materialising vector primitives, and
financial filings are wall-to-wall ruled tables.

Re-run with a 4-hour cap: **3/3 identical, 1,338 chunks**, so the corpus total is
**95/95 and 5,810 chunks**. And that total is an unplanned cross-check --- 5,810 is
exactly the `n_chunks` recorded for `docstruct_geo` in `reports/ohr_results_span.json`,
a run made days earlier on Colab through the benchmark harness rather than through
`parse()`. Two independent paths agreeing to the chunk is better evidence than either
alone. **The timeout is still reportable**: these are the same documents FinanceBench is made
of, so "DocStruct is slow on long financial filings" is now measured on two independent
corpora rather than asserted from one anecdote.

**What this does not cover, and the paper says so:** determinism holds *within* a
version, not across versions — a release that changes chunking changes boundaries, so
a persisted index needs a pinned version. And this run is geometry-only. The hybrid
path goes through CUDA, whose kernel selection is not guaranteed bit-reproducible, and
this machine has no GPU (`torch.cuda.is_available()` is False), so the hybrid claim
stays unverified rather than assumed. Geometry-only is pure Python and NumPy and has
no such caveat.

---

## Stage 24 — the internal corpus no longer matches its own gold (2026-08-16)

Trying to ablate the two extraction defects surfaced something worse than either.

`scripts/ablate.py` returned `MRR=0.0` on document after document. Not a bad
invocation: **the arXiv corpus on disk is a different set of documents from the one
`benchmark_qa_v6.json` was generated against.** `doc1.pdf`'s gold asks about air
pollution monitoring in Macau; `doc1.pdf` on disk is *ParVL: Parallel Scaling and
Expandable Compute Allocation for Multimodal LLMs*.

Measured across every document the gold and the disk share a filename with:

|                                             |              |
| ------------------------------------------- | ------------ |
| documents whose gold is findable in the PDF | **0**  |
| documents whose gold matches nothing        | **65** |

Not partial drift. The filenames were reused for entirely different papers, almost
certainly by a re-fetch that renumbered `doc<N>.pdf` positionally instead of keying on
identity. `datasets/verify.py` passes 68/68 because the manifest was regenerated from
the *new* files, so manifest and disk agree with each other and neither agrees with the
gold.

**Consequences, stated plainly.**

1. **The internal-corpus table in the paper is not reproducible today.** MRR 0.8203 and
   the rest were valid when measured — they are consistent with each other and with the
   two independent reproductions recorded in `results.md` — but no one can re-run them
   against the corpus now on disk.
2. **Three ablation deltas the paper quotes are in the same position**: the chunk-floor
   +0.0429, XY-cut −0.0101, and the vision detector's +0.0443 (p=0.0026), which is the
   *only* corpus where the detector shows an effect.
3. **No ablation can run until this is repaired.** That blocks measuring `BAND_SPLIT`,
   which is the fix for the reading-order defect.

**What is unaffected:** every external number. OHR-Bench, the PMC section metric, the
threshold sweep and the determinism run all use corpora fetched by scripts that key on
document identity (`ohrbench_manifest.json` and `pmc_manifest.json` carry per-document
checksums that verify today). The paper's headline results do not depend on the broken
corpus.

**Repair.** `fetch_dataset_v2.py` must key on `arxiv_id`, not on positional filename,
and the gold must be regenerated or the original PDFs recovered by id from
`dataset_manifest_v2.json` — which still records `arxiv_id` per entry, so the original
document set is recoverable even though the files are not.

Until then the honest move is to say so in the paper rather than present internal
numbers as reproducible, and this is a second instance of the failure class from
Stage 20: a manifest treated as evidence about files it does not actually describe.

---

## Stage 25 — where the corpus went, traced through git (2026-08-16)

**The 65 documents were never committed.** `data/raw-pdfs/` has been in `.gitignore`
since `03a6bc9`, and the only PDFs ever tracked are four arXiv samples and three
fixtures from the initial commits. So the originals cannot be restored from git
directly. What *is* tracked is the manifest that describes them, and that is enough to
date the break and to recover most of the corpus.

**Timeline, from the manifests' own history:**

| date                 | commit      | state                                                             |
| -------------------- | ----------- | ----------------------------------------------------------------- |
| 2026-06-26           | `d82c25d` | v1 manifest, 24 entries,`doc25 = 2606.27377v1`                  |
| 2026-07-23           | `a0151b9` | **v6 gold committed** — 558 questions, 92 documents        |
| 2026-07-23           | `00e9325` | v6 benchmark run, MRR 0.8203. Corpus and gold agreed here         |
| 2026-07-23           | `03a6bc9` | manifest_v2, 47 entries                                           |
| 2026-07-24           | `4cc88ab` | manifest_v2, 67 entries,`doc51 = 2606.27377v1`                  |
| **2026-08-06** | `dbbc979` | manifest_v2, 68 entries,**`doc1 = 2608.04010v1` (ParVL)** |

**The proof is in the arXiv identifiers.** All 31 ids in the corpus now on disk are
`2608.*` — posted in **August 2026**. The gold was committed on **23 July**. A July
corpus cannot contain August papers, so the swap is dated to between 2026-07-24 and
2026-08-06, and the current manifest is byte-identical to `dbbc979`'s for all 68
entries. The v6 benchmark ran on 23 July, before the swap, which is why its numbers
were valid and reproduced twice at the time.

**The same paper appears under two filenames across manifests** — `2606.27377v1` is
`doc25` in v1 and `doc51` in the July v2 — which is the renumbering bug visible in the
record rather than inferred: a re-fetch that had lost its dedupe key assigned new
positional names to papers already in the corpus.

**56 of 92 documents are recoverable, and verified.** `reports/corpus_recovery_map.json`
maps filename to arXiv id, built only from pre-August manifests and accepted only where
the manifest's title shares content words with that document's own gold questions --
so each entry is checked against the gold rather than assumed from filename order. The
remaining 36 appear in no committed manifest and are lost unless they exist in a
backup outside this repository.

**Consequence.** A partial re-fetch restores 56 documents with correct identity, which
is enough to re-run ablations on a 56-document subset and enough to state the internal
table's provenance honestly. It is not enough to reproduce the 92-document numbers
exactly, and the paper should not claim otherwise.

## Stage 26

**2026-08-28 — Paper ported to the ACL 2023 template, rewritten, and cut to 8 pages
total; two review rounds answered; the section result given a chance floor.**

Supervisor feedback opened this stage: the abstract was too long, the title odd, and
the method, corpora and results sections read as jumbled AI prose. The draft was also
still on stock `article` with a hand-rolled two-column geometry.

**Template.** `paper/` now builds on `ACL2023.sty` with `acl_natbib` author-year
citations. That is not a class swap: numeric citations had to become author-year at
every site, `geometry` and the duplicate `natbib`/`hyperref` loads had to go, the
negative-results section became the mandatory unnumbered `Limitations`, an Ethics
Statement was written, and the appendix was folded into a footnote. `anthology.bib`
from the venue zip is the right source for *ACL entries and is deliberately not
committed (43 MB).

**Page budget.** The venue limit turned out to be 8 pages for the *whole PDF*,
references included — not 8 body pages with a free tail, which is what the ACL 2023
instructions describe and what the first port assumed. That is a materially tighter
constraint and cost real content: two figures (threshold sweep, size confound, both
kept as prose), eight references, the Reproducibility appendix, and a compression pass
over every section. Recorded in `CLAUDE.md` so the next session does not re-learn it.

**Anti-slop.** The rewrite ran against a mechanical gate now living in
`.claude/skills/acl-paper/scripts/gate.py`. Em-dashes went 40 → 0, bolded list
lead-ins 7 → 0, weak qualifiers 18 → 0; total hits 88 → 11, the remainder being
`rather than` constructions that carry factual contrast and one statistical
"significant". The gate itself had two false positives worth fixing: `rather` inside
`rather than`, and `significant` beside a p-value.

**A real error, found by review.** The claim "unstructured is 3.9× more efficient on
rank quality per token" attached the raw context ratio (2194/560) to an efficiency
claim. The efficiency ratio is 1.1664/0.3217 = **3.63×**. Both numbers now ship with
the right label. This is the failure mode the claim ledger exists to catch, and it
survived several drafts before an outside reader caught it.

**Chance floor for the section metric.** A reviewer argued §5.3 might be a chunk-count
contest, since Pk and WindowDiff both reward matching the gold segment count. The
correlation is real — ρ(|chunks − 25|, Pk) = 0.821, p = 0.023 — so the objection
needed an answer rather than a rebuttal. `scripts/section_random_baseline.py` places N
boundaries with no knowledge of the document. Random at n=27 scores Pk 0.499;
`docstruct_geo` scores 0.342. The result survives, and it is bigger than the paper
claims: **five of the seven chunkers do not clearly beat random placement at their own
chunk count**, and llamaindex is 0.058 Pk *worse* than chance.

**But it cannot be printed yet.** The floor is 122 documents, the tool table is 134,
and the 134-run's per-document scores did not survive its Colab session —
`.cache/section_ckpt/` holds a 6-document pilot and `reports/section_scores.json` holds
only aggregates. A floor measured on a different subset than the tools is not a floor.
Re-running the PMC scoring with per-document output retained is now the cheapest of
the three queued GPU jobs. **Lesson: an aggregate-only report cannot be re-cut later;
keep per-document output from any run that might need a baseline beside it.**

**Size-neutrality, measured rather than assumed.** Spearman ρ between mean chunk width
and MRR is +0.571 under span, −0.679 under page, and **+0.036 under region** (n=7,
none significant). The sign reversal is the paper's thesis; region sitting at zero is
the first measurement that the region rule behaves as designed. Signs only — seven
tools cannot support a magnitude claim, and a reviewer proposing this as the headline
number had assumed ±0.85.

**Scope hedges added.** Every number comes from one retrieval configuration, and the
paper now says so where the claim is made. The PMC section is now explicit that it
measures structural fidelity and not retrieval quality: a publisher wrote those
sections for a human reader, and a chunk that spans two of them may still serve a
question needing both.

**What both reviews converged on independently:** the embedder is a live, untested
variable, and the fixed-encoder protocol may itself be conditioning the inversion.
That is now the gate on submission (`memory/roadmap.md`), not a revision to promise.

---

## Stage 27

**2026-09-02 — The paper rewritten around the system instead of the finding.**

The draft had been reframed in Stage 26 to lead with the relevance-rule inversion,
with DocStruct introduced as "our instrument". A rewrite brief
(`paper/DocStruct_Claude_Rewrite_Prompt.md`) asked for the opposite ordering: the reader
should understand the whole pipeline before meeting the leaderboard analysis, and the
inversion should read as something the evaluation revealed.

**What changed.** Title is now *DocStruct: Deterministic Structure-Aware Chunking of
PDFs for Retrieval*. The abstract opens on lost page structure and reaches the
inversion in its last sentence. The introduction states the parsing problem for four
paragraphs before any evaluation appears. Method grew from five compressed paragraph
stubs to six subsections plus caching, each naming the object it hands the next stage:
detection → proposals, fusion → blocks, ordering, extraction, hierarchy →
`SectionPath`, assembly → chunks. Results is organised by question, and the negative
results keep their place in the body per repo rule 9. Contributions now list the
system first and the methodology finding fourth.

**New figure.** Figure 1 is a full end-to-end architecture diagram in TikZ: the two
detectors inside a dashed "layout evidence" group, then the vertical chain with the
intermediate object named on each arrow. It replaces the compact five-stage sketch,
which showed the stages but not what flowed between them.

**Content restored from the codebase, not invented.** Caching now has a subsection,
because it is what made the ablations affordable and it explains why chunking config
is excluded from the `BlockCache` fingerprint. Extraction gained the font-scaled
word-gap tolerance, the raw-text coverage guard on partly ruled tables, the gated
furniture and multi-page-table passes, and the containment pass that dropped 28% of
content and was reverted. Hierarchy gained the numbering-before-font-rank rule and the
reverted breadcrumb-injection experiment.

**Where the brief and the repo contract disagreed, the contract won.** The brief
permitted quoting +0.0429 MRR for the `MIN_CHUNK_TOKENS` floor and the MIN=600
comparison. Both come from the internal arXiv corpus withdrawn in Stage 24, so neither
is in the paper. The floor is now argued from its mechanism, the withdrawal is stated
in Limitations as its own paragraph, and one `\todo{}` marks the ablation for re-running
on OHR-Bench. Same treatment for the font-spacing and XY-cut deltas: described
qualitatively, no numbers.

**Two defects fixed while checking the build.** `\S\ref{sec:limitations}` resolved to
the Conclusion's number, since a `\label` after `\section*` picks up the previous
counter; both sites now say "Limitations" in words. And `gate.py`'s `todo` /
`unverified` patterns were written `r"\todo\{"`, which matches the literal string
`\todo\{` and can never fire, so the gate had been reporting 0 markers regardless of
the file. Fixed; it now reports the 1 real `\todo{}`.

**State.** Mechanical gate 11 → 0 style hits (1 `\todo`, 0 `\unverified`).
`pdflatex` + `bibtex` clean: 0 errors, 0 overfull boxes, 0 undefined references.
**12 pages, Limitations starting on page 11.** The Stage 26 budget is 8 pages for the
whole PDF, so this draft is roughly 4 pages over and is explicitly a first pass: the
brief asked for narrative completeness before compression. The compression pass is the
next piece of work, and `compression_patterns.md` is the tool for it.

---

## Stage 28

**2026-09-03 -- Pass 2: the paper compressed by ChatGPT, 12 pages to 9.**

Pass 1 (Stage 27) traded page count for narrative completeness and landed at 12 pages
against an 8-page whole-PDF budget. Pass 2 was run through the ChatGPT bridge
(`gpt automation/gpt.ps1`) under the /gpt protocol: GPT authored every compression, this
session only adjudicated, validated and assembled. No paragraph was shortened locally.

**Protocol.** All 74 prose paragraphs were extracted with IDs and word counts. Round 0
asked GPT for an allocation plan only, one line per paragraph, plus a verdict on each
float. It returned a plan summing to 4,000 words and proposed cutting Table 3 and
Figure 2 and shrinking Figure 1. Rounds 1 to 11 sent the paragraphs themselves in
batches with per-paragraph targets and a hard output contract.

**Adjudication.** Accepted: the word allocation, the Figure 1 shrink (11cm to 8cm), and
the P37/P38 corpora merge. Rejected: cutting Figure 2, because it is the visual
statement of the headline claim and GPT priced the saving at 0.10 page. Rejected:
cutting Table 3, because the condition attached to that acceptance, moving the domain
losses into P49 as explicit numbers, was not met. Rejected: the P70/P72 merge, which put
domain coverage under a heading about withdrawn chunking parameters. Six GPT targets
were larger than the current text and were reset to KEEP, since a compression pass does
not expand.

**Result.** Prose 7,219 -> 4,087 words, a 43% cut. 12 pages -> 9. Body ends on page 7,
Limitations and Ethics run to page 8, references end on page 9. Mechanical gate 0 style
hits, 1 `\todo{}`, 0 `\unverified{}`. `pdflatex` + `bibtex` clean: 0 errors, 0 overfull
boxes, 0 undefined references. Still one page over budget; the unspent levers are the two
float cuts above plus roughly 350 further prose words.

**Two failure modes worth recording.**

*The bridge returns stale replies.* Sending batches in a loop returned the previous
message's answer several times, because `gpt_bridge.py` clicks send with a 15s wait on
the send button and that button is hidden while a reply is still streaming. The timeout
propagates, the scrape then reads the old message, and it looks like a successful round.
`send.ps1` now verifies that the reply contains the batch's first paragraph ID and
retries. Coverage was audited against the full ID set before assembly. **Lesson: a
browser-scraping bridge needs an application-level identity check on every reply; a
non-empty response is not evidence that your message was answered.**

*The bridge silently eats LaTeX escapes.* ChatGPT renders replies as markdown, and
markdown consumes a backslash before ASCII punctuation, so `\%`, `\_` and `\#` all
arrive bare in the scraped text. Eight bare `%` (each one a comment that eats the rest
of its line), the underscores in `RELEVANCE_REGION_MIN_OVERLAP` and `llamaindex_sem`,
and `\# unvalidated` all came back broken. A repair round did not fix it, because GPT
was emitting the escapes correctly and the transport was removing them. Restored
mechanically on the way in. **Lesson: any character markdown escapes cannot round-trip
through this bridge; validate against the source paragraph, not against what the model
appears to have written.**

Backups of the pass-1 draft are `paper/main_backup_pass1.pdf` and
`paper/main_backup_pass1.tex`.

---

## Stage 29

**2026-11-20 — Gold extraction: a few full-width lines no longer veto the column split.**

`test_a_few_full_width_lines_do_not_veto_the_gutter` had been failing on `main` since
3c7ded8. That commit stopped the gold extractor cutting words on single-column pages by
requiring a band of exactly-zero word crossings, but a title, a full-width equation or
a footer crosses every point of a real gutter, so those two-column pages were read as
one column again and their lines welded together.

**Fix.** `_column_gutter` accepts the widest middle band that stays under the existing
2%-of-words crossing limit, at least 5pt wide. `_page_text` no longer crops at the
gutter: it groups words into lines, keeps any line that crosses the gutter whole, and
emits left column, right column, then that line, so nothing is cut in half. doc3.pdf
p2, the page 3c7ded8 was written for, is still read as one column.

**Measured** on the 3,558 OHR-Bench human gold spans, whitespace-blind, on the span's
own page, pdfplumber text only (no tool involved):

| page text | found | plain substring |
|---|---|---|
| no split | 1,730 | 1,453 |
| crop at zero-crossing gutter (old) | 1,825 | 1,507 |
| crop at tolerant gutter | 1,833 | 1,512 |
| **band reading at tolerant gutter (kept)** | **1,846** | **1,524** |

Pages split: 266 old, 395 new. The crop-at-tolerant variant lost 2 finance spans to cut
words; band reading is best or tied in every domain. Gold already generated
(`benchmark_qa_v9.json`) used the old extractor; spans are verbatim-validated either
way, so they stay valid, but the new extractor yields gold from more two-column pages.

## Stage 30

**2026-11-20 — Equal-context-budget rerun (review 1, R2).**

The reviewer's point: DocStruct returns about four times more context per query than
Unstructured at k=5, so the span lead could be context volume, not layout. We raised
each small-chunk baseline's top-k until its context words matched `docstruct_geo` at
k=5 (2,328 words): unstructured k=20, langchain k=17, llamaindex k=8. Every tool was
also rerun at k=5 on the same install, so no comparison mixes library versions.

The 14 runs (7 configurations x span/region) ran in parallel on GitHub Actions
(`.github/workflows/budget-matched.yml` on `bench/budget-matched`, run 44727565429,
33 minutes; the laptop needed 4-6 hours serially). The k=5 reruns reproduce the
headline within 0.003 MRR; langchain and llamaindex are identical to four places.

| tool | k | words | span MRR | region MRR |
|---|---|---|---|---|
| docstruct_geo | 5 | 2328 | 0.7048 | 0.6568 |
| unstructured | 20 | 2193 | 0.6616 | 0.6091 |
| langchain | 17 | 2137 | 0.6450 | 0.6080 |
| llamaindex | 8 | 2264 | 0.6525 | 0.5932 |

The lead holds under both rules, every paired 95% interval above zero
(`reports/budget/summary.md`, `scripts/budget_compare.py`). Raising k moves MRR little
by construction; recall is where it shows, and unstructured k=20 recalls more under
span (0.800 vs 0.789). Not covered: the hybrid `docstruct` (not rerun), and matching by
resizing the baselines' chunks. Paper §5.1 and Limitations updated.

## Stage 31

**2026-11-20 — Review follow-ups: one-install Table 1, Docling, LumberChunker, chunk-size sweep; geometry-only by default.**

**Runs.** GitHub Actions: `bench/review-runs` (run 44739832582: chunk-size sweep on
OHR-Bench, Docling in 8 shards, baselines with enlarged chunks), `bench/table1` (run
44752243853: every Table 1 cell not yet on the pinned install) and `bench/lumberchunker`
(runs 44747858298 and 44759967198). PMC sweep ran locally because Europe PMC returns
HTTP 403 to runner IPs. Everything is summarised by `scripts/review_summary.py` in
`reports/review/summary.md` and `reports/review/table1.json`.

**The published page column was stale.** `docstruct_geo` scored 0.4703 under `page` in
`reports/ohr_results_page.json`; the identical chunks (5,810, 2,328 words/query) score
0.7235 on current code, reproduced locally through `docstruct.cli benchmark`. fec63ae
(2026-08-07) made DocStruct chunks declare every page they span; the 2026-08-11 page run
resumed from `bench_ckpt_<tool>_<relevance>.json` checkpoints written before it. The
other tools' page scores reproduce (unstructured 0.7957 vs 0.795, langchain 0.756,
llamaindex 0.7294). Span and region were never affected.

**Table 1 (one install).** span / region / page MRR: docstruct (geometry-only) 0.705 /
0.657 / 0.724; LumberChunker 0.710 / 0.699 / 0.785; Docling 0.666 / 0.629 / 0.797;
pymupdf4llm 0.699 / 0.604 / 0.671; unstructured 0.657 / 0.603 / 0.796. Among model-free
tools DocStruct is 1st under span (tied with pymupdf4llm, p=0.33) and region (every
p≤0.001) and 5th under page. LumberChunker (Gemini 3.5 Flash-Lite, temperature 0, paper
prompt, 550-token windows over PyMuPDF blocks, ~9,500 calls) ties us under span and
beats us by 0.043 region and 0.063 page with 1,057 words/query; it leads region in all
four domains. Its chunks are not repeatable: 52 vs 55 on one paper in two runs.
Spearman(mean chunk words, MRR) over eight systems: page −0.95 (p<0.001), span +0.12,
region −0.24.

**Enlarged baseline chunks** (unstructured 4400/3200 chars, langchain 8500, llamaindex
2400; calibrated on 4 docs, so langchain and llamaindex overshoot to 4,488 and 6,031
words/query): span lead gone (−0.006 to 0.000, every p>0.3), region lead holds (+0.027
to +0.052).

**Chunk-size sweep** (docstruct_geo, MIN 100/150/200/300/400 at MAX 500, plus 200/800).
OHR-Bench: nothing beats 200/500 significantly; MIN 300/400 lose 0.007/0.012 under
region. PMC (122 of 126 docs with gold on this machine): Pk 0.329 at MIN 100 vs 0.345 at
200; WindowDiff best at 200/800 (0.413 vs 0.424). Kept 200/500.

**Decision.** Geometry-only is the default and the paper's DocStruct; the vision
detector is reported only as DocStruct+vision in the failure analysis. Paper rewritten
around the trade-off: best model-free chunker, beaten by an LLM chunker that costs
model calls and repeatability.

## Stage 32 -- Docling and LumberChunker on PMC section boundaries (2026-11-21)

Same gold as Stage 20 (`data/qa/pmc_sections.json`, 122 scorable papers), eight shards per
tool on Actions (run 44773185163). LumberChunker lost 38 papers when Gemini credits ran
out; after topping up, the missing papers were rerun on their own (run 44864250733,
`.github/pmc_missing.txt`) with 0 errors. Pk / WindowDiff, lower is better:

| System | Pk | WindowDiff | Chunks/doc | Docs |
| --- | --- | --- | --- | --- |
| docstruct_geo | 0.3447 | 0.4240 | 27.0 | 122 |
| LumberChunker | 0.4793 | 0.6486 | 60.6 | 122 |
| Docling | 0.5926 | 0.8706 | 106.5 | 122 |

Paired bootstrap against docstruct_geo, Pk: LumberChunker +0.135, Docling +0.248;
WindowDiff +0.225 and +0.447; all intervals exclude zero. Kept: a structure result in
our favour against both, unlike retrieval where LumberChunker leads. Added to paper
Table 2, README, claim ledger. The row N differs from the 134-paper rows and is shown.

## Stage 33 -- Embedder x retriever sweep (2026-11-22)

Actions run 44870393583 (`bench/embedder-sweep`, 2h10m): docstruct_geo, pymupdf4llm,
unstructured, langchain, llamaindex x {all-MiniLM-L6-v2, bge-base-en-v1.5,
e5-base-v2} x {span, region, page}, 3,558 questions per cell; dense, BM25 and hybrid
scored from the same run. Docling, LumberChunker and llamaindex-sem not included.
`scripts/sweep_summary.py` (paired bootstrap, 2000 resamples, seed 0) writes
`reports/sweep/summary.md`; raw `sw_*.json` (60 MB) stay local, the run artifacts hold them.

**Result.** docstruct_geo ranks first in 20 of 27 cells. Region 9/9 (8 significant;
MiniLM dense p=0.72). Span 8/9 (6 significant; MiniLM dense, pymupdf4llm +0.005,
p=0.46). Page: first only with BM25 (+0.017 over unstructured); 4th in all six dense and
hybrid cells, behind unstructured by 0.040 to 0.133 (p<0.001). BM25 scores are identical
across embedders, as expected. Embedder change moves hybrid MRR by at most 0.056 for any
tool and leaves the page ranking unchanged.

**Kept.** Result reported in the paper (Results, "Embedder and retriever"). The page
loss stands in the main text; it is not an artefact of the small embedder.

## Stage 34 -- Docling and LumberChunker in the embedder sweep (2026-11-22)

Actions run 44957049218 (`bench/sweep-docling-lumber`, 54 jobs): Docling (8 shards per
cell) and LumberChunker (answer cache reused) x {bge-base-en-v1.5, e5-base-v2} x {span,
region, page}, same 3,558 questions. MiniLM not run for either. Docling shards merged
into one `sw_docling_*.json` per cell; `scripts/sweep_summary.py` needed no change.

**Result (18 cells, 7 tools).** docstruct_geo first in 5, LumberChunker in 11, Docling in
2. docstruct_geo keeps BM25 under span (+0.012 over LumberChunker, p<0.01) and ties span
hybrid. LumberChunker leads region dense and hybrid by 0.027 to 0.056 and page hybrid by
0.053 to 0.055 (all p<0.001). Docling leads page dense by 0.097 to 0.115 (p<0.001). The
27-cell "20 of 27" figure covers the five model-free tools only; `summary.md` now mixes
tool sets per cell (9 MiniLM cells have five tools).

**Kept.** Added to the paper's Embedder and retriever paragraph, losses included; the
paragraph was compressed to hold 8 pages. Fixed two literal tab characters that had
replaced `\t` in `\texttt`. Raw shards backed up to `../DocStruct_backups/sweep-ext-2026-11-22/`.

## Stage 35 -- A/B harness on Actions and all-evidence recall (2026-12-24)

`scripts/ab.py` and `.github/workflows/ab.yml` compare two refs on OHR-Bench (95 docs) and
FinanceBench (84 docs), geometry-only, parsing each document once per ref and scoring span,
region and page from the same chunks. Indexing is per document, so sharding cannot change a
score. `benchmark_tool(exact=True)` ranks by brute-force cosine: on random vectors, Chroma's
HNSW returned different neighbours for identical inputs at 600 and 1,500 chunks (not at 150).

All-evidence recall is 1 only when the top-k covers every evidence row of a question.
FinanceBench has 35 of 150 questions with evidence on 2+ pages. OHR-Bench has none: all
5,039 QA in its source file carry one evidence page, so the fetch script drops nothing.

**A/A run (main 33f46a3 against itself, Actions run 51450317930, 17 min).** Chunks and all
rows identical, 0 failed documents. This is the baseline:

| corpus | mode | MRR | Recall@5 | all-evidence@5 | all-evidence@5, 2+ pages |
|---|---|---|---|---|---|
| OHR-Bench | span | 0.7049 | 0.7889 | 0.7889 | - |
| OHR-Bench | region | 0.6568 | 0.7841 | 0.7841 | - |
| OHR-Bench | page | 0.7236 | 0.8825 | 0.8825 | - |
| FinanceBench | span | 0.2712 | 0.3968 | 0.4000 | 0.1143 |
| FinanceBench | region | 0.1828 | 0.3016 | 0.3200 | 0.0571 |
| FinanceBench | page | 0.2455 | 0.3915 | 0.4067 | 0.0571 |

Parse time: OHR-Bench 854 s for 3,787 pages, FinanceBench 3,959 s for 12,013 pages, two
documents at a time per runner. Per-document time between the two identical sides varied by
-9% to +15% on OHR-Bench and -3% to +3% on FinanceBench; corpus totals agreed within 0.2%.

**Kept.** Measurement only; no pipeline change.

## Stage 36 -- Single pass over pages (2026-12-24)

**Why.** Each page was parsed twice (detection, then extraction), parsed pages were held
until the file closed, and every block crop clipped every object on the page.

**The old 30-minute timeouts (Stage 23) did not reproduce.** `JPMORGAN_2022Q2_10Q`
(197 pages) takes 105 s on the August code (5ca8ecb), same output as the 0.5.0 base. Table
density is not the cause: its busiest page has 110 path objects, and tables took 2.2 s of a
51.5 s staged run. No page in that file took over 0.9 s. What it did have is 1.4 GB held
per process, with four running at once on a 16 GB machine. Paging is the likely cause and
is **not proven**: capping one process's working set gave soft faults but no slowdown.

**What is really slow** is vector-heavy figures: pdfminer reads each path operator in Python.
One `natcomm__PMC12852918` page (12.9k objects) needed 18 s to parse.

**Result.** CPU s/page, min of 2 runs, two-page cuts, summed over 7 files:

| version | sum | peak MB |
|---|---|---|
| base | 11.09 | 86 |
| one pass, pages released | 6.40 | 69 |
| reject objects outside the block before cropping | 5.30 | 65 |
| build only the fields we read | 3.30 | 58 |

Whole 197-page filing: 142.9 s to 59.6 s wall, 1,383 MB to 70 MB. Figure clustering in NumPy
takes 0.38 s instead of 10.3 s on 4,999 separate marks; real pages sampled never exceeded
0.08 s there. `to_json()` plus `markdown` byte-identical on 57 two-page cuts (final code);
on 21 whole documents and the 197-page filing before the clustering change.

**Prototype, not merged.** pypdfium2 characters: 5.7x less CPU than the new pdfplumber path
on 12 cuts, and character counts within 0.3% except on arXiv papers (up to 2.7%). Vertical
boxes differ by about 1 to 2 pt and font size is unscaled on some files (off by 4 to 5 pt),
so it would change blocks and headings. It needs a full benchmark, not a drop-in swap.

**Kept.** Page-level process parallelism not added: not measured here.

## Stage 37 -- Two corpora for questions whose evidence spans pages (2026-12-24)

FinanceBench has 35 questions with evidence on 2+ pages, too few to judge cross-page work.
Two public corpora join the A/B harness, chosen and filtered before any DocStruct score on
them was computed. `"corpora"` in `.github/ab.json` picks which corpora a run uses.

| corpus | docs | pages | evidence rows | questions | on 2+ pages | gold licence |
|---|---|---|---|---|---|---|
| UDA-QA papers | 245 | 2,628 | 1,294 | 694 | 305 | CC-BY-SA-4.0 |
| UDA-QA reports | 20 | 2,699 | 68 | 51 | 0 | CC-BY-SA-4.0 |
| MMLongBench-Doc | 81 | 3,664 | 880 | 490 | 209 | CC-BY-NC-4.0 |

**UDA-QA selection.** Papers: the first annotator who gave evidence, text evidence only,
every highlighted sentence located in the PDF; a paper enters when at least one question has
evidence on 2+ pages and brings all its usable questions. So the share of multi-page
questions is a property of the rule, not of the source. Dropped questions: 258 with a
sentence not found in the PDF, 153 without usable evidence. Reports: the first 20 filings by
SHA-256 of the name. Every report question sits on one page, so reports only test long files.

**MMLongBench-Doc selection.** Left out: unanswerable questions, questions without an evidence
page, 39 documents without a text layer, 15 that are also in OHR-Bench by content. Eight
documents also occur in FinanceBench and stay; no question is shared. The gold names pages and
quotes no text, so span and region do not apply. Questions are split by evidence: text or
table 212, chart or figure 240, layout 38. Page mode only asks whether the right page was
retrieved, so a chart question can pass although its answer is not in the text.

PDFs are downloaded by each job and never cached or uploaded, because redistribution is not
clearly allowed. SHA-256 is checked against `reports/<corpus>_manifest.json`.

**Reachability** (`gold_reachability.py`, pdfplumber text): UDA span 82.0%, region 59.5%;
MMLongBench 99.4% of evidence pages have text. The UDA figure depends on the extractor: on
every third paper (82 papers, 405 rows), PDFium text of the evidence page reaches 100% span
and 98.5% region. That is partly by construction, since the gold was located in PDFium text.
On the same rows, span also fires on some 400-word window two or more pages away from the
evidence for 39% of rows, region for 10.6%. Read UDA by region and page; span flatters.

**A/A run (main 33f46a3 against itself, Actions run 51460310205, 13 min).** Chunks and scores
identical. This is the baseline:

| corpus | mode | MRR | Recall@5 | all-evidence@5 (n) | all-evidence@5, 2+ pages (n) |
|---|---|---|---|---|---|
| UDA-QA | span | 0.6045 | 0.8642 | 0.8188 (745) | 0.7475 (305) |
| UDA-QA | region | 0.4452 | 0.7335 | 0.6617 (745) | 0.5672 (305) |
| UDA-QA | page | 0.5039 | 0.7996 | 0.7356 (745) | 0.6393 (305) |
| MMLongBench-Doc | page | 0.3879 | 0.5989 | 0.5796 (490) | 0.4067 (209) |
| - text or table | page | | | 0.5896 (212) | 0.4286 (91) |
| - chart or figure | page | | | 0.5667 (240) | 0.4100 (100) |
| - layout | page | | | 0.6053 (38) | 0.2778 (18) |

MRR and Recall@5 are per evidence row, all-evidence per question. Parse time per ref: UDA
1,021 s, MMLongBench 1,077 s, two documents at a time.

**Defect found.** Three UDA reports (APD_2019, MA_2009, RSG_2016) crash `parse()` with
pdfplumber's `ValueError: Bounding box ... parent page bounding box`; their pages have an
origin other than (0, 0). They score zero and take 11 of the 51 report questions. Not fixed.

**Reading order.** `scripts/score_order.py` runs the order tests of olmOCR-bench (ODC-BY-1.0;
drafted by a language model, then checked by a person) on its 196 born-digital multi-column
pages, 747 tests. DocStruct at 8697559: 0.1566, with 619 of 747 tests failing because the
passage is not found intact. Controls: plain pdfplumber, which ignores columns, 0.1499; the
PDF's own text order through PDFium 0.8527. Seven pages crash in pdfminer (`PdfminerException:
PDF stream object ... does not have attribute 'N'`) for both pdfplumber and DocStruct.

**Kept.** Measurement only; no pipeline change.

## Stage 38 -- Pre-release review and fixes for 0.5.0 (2026-12-24)

Two rounds of adversarial review of the whole package, each finding confirmed by a repro.
Fixed: password check skipped on a cache hit, shifted page origins, config leaking between
threads, undocumented errors on damaged PDFs, unbounded table finding, stale and mixed index
entries, input files overwritten by an export, API keys redirected through `.env`.

The vision detector and its fusion step are removed. Blocks and chunks on 95 OHR-Bench
documents were identical without them (Actions run 51455199014).

Text after a references heading is now dropped only when it reads like citations
(`REFERENCE_MIN_CITATION_DENSITY`). OHR-Bench Recall@5: span +0.0014 (p=0.04), region +0.0020
(p=0.03), page +0.0025 (p=0.009); MRR changes are not significant; FinanceBench has no change
(run 51460105281). Kept.

The remaining fixes change no chunk on OHR-Bench or FinanceBench, 179 documents (run
51488275820, before the last three small fixes: `.env`, numbered exhibits, impossible glyphs).

Still open: text beside a table can be dropped when their boxes overlap; parse time grows with
the square of the number of blocks on a page (2,000 one-word paragraphs take about 13 s);
pages rotated by 180 degrees come out with reversed characters.

## Stage 39 -- Columns split at real gutters (2026-12-24)

**Problem.** Lines were joined across the page before columns were looked for, so blocks
crossed the gutter. Columns then came from gaps between block centres, which also moved
short headings ahead of the text on one-column pages.

**Change.** `geometry/columns.py` finds tall empty rectangles between words and accepts one
only with prose on both sides. It then repeats above, left, right and below, so three or more
columns and changing counts need no separate code. PDF drawing order is used only as evidence:
columns are drawn one after the other, table rows across. Thin rules and ruled tables stop a
gutter. `MULTI_COLUMN`, `BAND_SPLIT`, `XY_CUT` and `utils/xy_cut.py` are deleted.

**Measured** on public gold, split by document. Thresholds were chosen on the tuning half.
The held-out half was scored once, then again after two late edits (subscript rows, and
dropping a start-alignment check), both chosen on tuning pages and the test paper.

| | tuning before | tuning after | held-out before | held-out after |
|---|---|---|---|---|
| OmniDocBench paragraphs uninterrupted (940 / 692) | 0.180 | 0.985 | 0.279 | 0.938 |
| OmniDocBench neighbours in order (1,005 / 782 pairs) | 0.490 | 0.910 | 0.540 | 0.882 |
| pages with a block across the gutter | 101/102 | 8/102 | 72/76 | 11/76 |
| olmOCR-bench order tests (357 / 368) | 0.112 | 0.796 | 0.171 | 0.837 |
| FinTabNet rows kept whole | 78/86 | 78/86 | 185/197 | 185/197 |
| ICDAR-2013 rows kept whole | 858/1241 | 858/1241 | 543/763 | 543/763 |

First held-out run: 0.925 uninterrupted, 0.879 in order, 14/76 crossing, olmOCR 0.840.
One-column pages with a block read before one above it: 366 of 597 before, 0 after.
Weakest held-out layout: pages mixing one and more columns, 0.791 uninterrupted.

**Tried and dropped.** Extending a found gutter into weaker neighbours cut tables whose one
side is prose. Image edges as stop lines broke pages made of image tiles.

**Retrieval** (Actions run 51488075199, 525 documents, against the 0.5.0 branch). Mixed at a
fixed five chunks:

| | mode | before | after | p |
|---|---|---|---|---|
| OHR-Bench Recall@5 (3,558) | span / region / page | 0.7903 / 0.7861 / 0.8850 | 0.7912 / 0.7830 / 0.8884 | 0.84 / 0.47 / 0.43 |
| OHR academic Recall@5 (631) | span / region / page | 0.5499 / 0.5721 / 0.8051 | 0.5277 / 0.5293 / 0.7971 | 0.04 / 0.0009 / 0.53 |
| UDA-QA all-evidence@5 (745) | span / region / page | 0.8309 / 0.6765 / 0.7544 | 0.7973 / 0.6443 / 0.8040 | 0.03 / 0.09 / 0.003 |
| FinanceBench MRR (150) | span / region / page | 0.2929 / 0.2071 / 0.2828 | 0.2626 / 0.2007 / 0.2578 | 0.19 / 0.72 / 0.26 |
| MMLongBench-Doc all-evidence@5 (490) | page | 0.5796 | 0.5653 | 0.38 |

Two causes explain the academic losses. Chunks no longer run past their size limit, so five
of them hold less text (UDA-QA 2,593 to 2,082 words). And bibliographies are now recognised
and dropped, as designed: all 12 OHR academic questions whose page disappeared from the
chunks ask about citations. `KEEP_REFERENCES` keeps them.

At an equal number of words (local, 631 OHR academic questions; 306 evidence rows from 60
UDA-QA papers), region recall at 1,000 / 1,500 / 2,000 / 2,500 words changes by +0.001 / -0.017 /
-0.027 / -0.020 on OHR (only -0.027 is significant) and by -0.004 to +0.014 on UDA-QA (none is).
Page recall changes by +0.051 / +0.016 / -0.001 / +0.009 on OHR and +0.085 / +0.072 / +0.041 /
+0.022 on UDA-QA; the gains at 1,000 words, and at 1,500 on UDA-QA, are significant.

**Equal words on all four corpora** (Actions runs 51494836150, bibliographies dropped, and
51494846301, kept; base v0.5.0). Recall in 2,000 words; * marks an interval, resampled by
document, that excludes zero.

| | mode | 0.5.0 | columns, dropped | columns, kept |
|---|---|---|---|---|
| OHR-Bench (3,558) | region | 0.7721 | 0.7719 | 0.7858* |
| OHR-Bench | page | 0.8670 | 0.8753 | 0.8898* |
| OHR academic (631) | region | 0.5563 | 0.5293* | 0.6095* |
| UDA-QA (745) | region | 0.6730 | 0.7283* | 0.7232* |
| UDA-QA | page | 0.7353 | 0.8287* | 0.8265* |
| MMLongBench-Doc (490) | page | 0.6594 | 0.6659 | 0.6677 |
| FinanceBench (150) | region | 0.3400 | 0.3216 | 0.3216 |

The UDA-QA gain comes from the column order. The OHR-Bench gain comes from keeping
bibliographies: some of its academic questions ask about citations.

**Loss.** FinanceBench span recall in 1,000 words falls from 0.3112 to 0.2672 (interval by
document -0.088 to -0.004), and on its 35 multi-page questions from 0.197 to 0.082. Column
splitting itself is not the cause: 4 of 168 evidence pages are split and none of their
questions changed. Text order on unsplit pages changed; 23 evidence rows lose and 12 gain.

**Section boundaries** (PMC, 122 papers, error rates, 95% interval of 0.6.0 minus 0.5.0):

| | published before | 0.5.0 | 0.6.0 | change |
|---|---|---|---|---|
| Pk | 0.3447 | 0.3551 | 0.3370 | -0.0181 [-0.0292, -0.0075] |
| WindowDiff | 0.4240 | 0.4364 | 0.4326 | -0.0038 [-0.0152, +0.0073] |

0.5.0 scores slightly worse than the published row. The likely cause is its rule that keeps
text after a references heading, but this was not isolated. 0.6.0 wins it back on Pk and not
on WindowDiff.

**Hang found by CI.** `parse_many` forked its workers on Linux; with other threads running, a
worker could deadlock and the pool never closed. Workers are now spawned.

**Kept**, with `KEEP_REFERENCES = True` as the new default. Chunk sizes were not raised to win
back the losses at five chunks.

**Limits added in review:** at most `GUTTER_MAX_SPLITS` splits per page, and no splitting when
most words have zero height.

## Stage 40 -- Answers that span pages (2026-12-24)

**Problem.** Questions whose evidence sits on 2+ pages have low all-evidence recall.

**Diagnosis**, tuning half (documents whose name has an even SHA-256; 138 UDA-QA papers, 39
MMLongBench documents, all with at least one such question). Evidence rows missing from the
top 5, multi-page questions only. "Across a break": both passages within 2,500 characters,
on two consecutive pages. MMLongBench names pages only, so that split is not possible there.

| | questions | all-evidence@5 | missing rows | in no chunk | rank 6-10 | rank 11-20 | lower | beside a hit |
|---|---|---|---|---|---|---|---|---|
| UDA region, across a break | 79 | 0.595 | 56 | 0 | 40 | 15 | 1 | 41 |
| UDA region, consecutive pages | 41 | 0.537 | 31 | 3 | 19 | 9 | 0 | 12 |
| UDA region, pages apart | 58 | 0.414 | 44 | 0 | 31 | 10 | 3 | 21 |
| UDA page, all three | 178 | 0.758 | 69 | 0 | 58 | 10 | 1 | 40 |
| MMLongBench page, consecutive pages | 73 | 0.438 | 117 | 2 | 40 | 40 | 35 | 27 |
| MMLongBench page, pages apart | 37 | 0.324 | 32 | 0 | 13 | 9 | 10 | 8 |

The text is in the chunks and ranks too low. "Beside a hit" overlaps the rank columns, and
means little on UDA: 5 of about 18 chunks are retrieved, so most chunks are beside a hit.
Page breaks rarely cut anything: 774 of 1,205 in the UDA papers lie inside one chunk, and only
74 of 346 paragraphs cut by a break have their halves in different chunks.

**Chunker options.** Change against 200/500, multi-page questions, tuning half. R = recall
at 2,000 words, A = all-evidence@5; * = 95% interval by document excludes zero.

| | UDA region (178) R / A | UDA page R / A | MMLongBench page (110) R / A |
|---|---|---|---|
| drop running lines at the page edge | -0.008 / -0.011 | -0.007 / -0.022* | -0.012 / -0.018 |
| that, and join paragraphs cut by the break | -0.004 / -0.011 | +0.009 / +0.000 | -0.014 / +0.000 |
| overlap at every boundary | -0.001 / -0.006 | +0.008 / +0.000 | +0.045* / +0.091* |
| no overlap | -0.001 / +0.000 | -0.002 / -0.006 | not run |
| 150/350, overlap 50 | -0.001 / -0.096* | +0.041* / -0.051 | not run |
| 100/250, overlap 40 | +0.019 / -0.146* | +0.050* / -0.129* | +0.058 / -0.045 |

The furniture rule tried here removed only repeated lines and numbers at the outer edge of a
page, not every repeated line. Joining did help one-page UDA questions (region R +0.035*),
not MMLongBench ones (+0.012), and was not run on held-out documents.

**Retriever options**, same chunks, same scores. These concern only our own retriever.

| | UDA region R / A | UDA page R / A | MMLongBench page R / A |
|---|---|---|---|
| a neighbour of a top hit takes slot 5 | -0.002 / -0.039 | -0.013* / -0.101* | +0.003 / -0.036 |
| chunks of the top hit's section first | -0.009 / -0.039* | -0.017* / -0.073* | -0.032* / -0.055 |
| MMR diversity, 0.8 | +0.001 / +0.000 | -0.000 / -0.017 | -0.003 / +0.000 |
| MMR diversity, 0.6 | -0.009 / -0.067* | +0.006 / -0.051 | +0.009 / -0.027 |
| BM25 on words without punctuation | -0.005 / +0.000 | +0.011 / +0.022 | +0.027* / +0.000 |
| embed 160-word windows, best one counts | -0.023 / +0.034 | -0.025 / -0.017 | -0.011 / -0.027 |

Neighbours of the top one or two hits, and never taking adjacent chunks, lost 0.08 to 0.10
region all-evidence@5 on 174 UDA questions. More chunks do help, but by giving more text: 8 instead of 5 lifts region
all-evidence from 0.529 to 0.736 for 3,094 instead of 2,064 words.

**Held-out half**, once per option. Actions runs 51497585130 (100/250, four corpora) and
51499567280 (overlap at every boundary, without FinanceBench).

| multi-page questions | n | 200/500 | 100/250 | overlap at boundaries |
|---|---|---|---|---|
| UDA region, recall at 2,000 words | 127 | 0.686 | +0.022 [-0.030, +0.075] | -0.004 [-0.032, +0.022] |
| UDA page, recall at 2,000 words | 127 | 0.813 | +0.076 [+0.039, +0.115] | +0.001 [-0.021, +0.024] |
| UDA region, all-evidence@5 | 127 | 0.488 | -0.134 [-0.218, -0.053] | +0.008 [-0.032, +0.048] |
| UDA page, all-evidence@5 | 127 | 0.677 | -0.102 [-0.185, -0.016] | -0.016 [-0.072, +0.034] |
| MMLongBench page, recall at 2,000 words | 99 | 0.632 | +0.050 [-0.003, +0.104] | +0.009 [-0.034, +0.050] |
| MMLongBench page, all-evidence@5 | 99 | 0.374 | -0.020 [-0.090, +0.046] | +0.040 [-0.040, +0.115] |
| FinanceBench region, recall at 2,000 words | 20 | 0.208 | +0.075 [+0.000, +0.175] | not run |

Context at five chunks: 2,049 to 1,417 words on UDA and 1,779 to 1,221 on MMLongBench for
100/250; within 15 words for overlap. On held-out OHR-Bench (1,922 questions), 100/250 gains
0.026 region and 0.030 page recall at 2,000 words (both significant) and loses 0.013 span
all-evidence@5 (significant).

**Page mode is lenient.** It credits every page a chunk touches, for every tool, even for one
short line. That rule was right about chunks that span pages. But when a chunk must hold 20
words of a page (or half of a shorter page), MMLongBench multi-page all-evidence@5 falls from
0.400 to 0.373, and the tuning gain of boundary overlap from +0.091 to +0.027. Not changed,
because it would move every published page number.

**Kept.** Only `Chunk.page_end`: a chunk that crossed a break named just its first page to
the user. The harness already knew all pages, so no score moves. **Not kept:** everything
else. 100/250 is the one real gain at equal words, but only by page, and it loses at five
chunks; the setting is described in `config.py`.

**Limits.** One embedder (MiniLM, which reads about 180 words of a chunk). FinanceBench has 35 such questions and was not diagnosed.
Retriever options were scored on the
tuning half only. Tuning blocks were parsed just before the 0.5.0 review fixes were merged;
rebuilding the chunks changes one of the 138 UDA papers. Held-out runs use the merged code.

## Stage 41 -- Paragraphs taken for headings (2026-12-24)

**Problem.** Heading size is judged against the median line of the page. On a page of tables,
figure labels or affiliations the normal text is the large text, so paragraphs became
headings, three lines each. One, "72 tokens perform best on ...", read as section number 72.

**Change.** More than `HEADER_RUN_MAX_WORDS` words in one style without a gap are body text. A
heading directly above in another size or weight stays a heading.

**Measured** (Actions run 51555658785, against 0.6.0). Recall in 2,000 words has no clear change
on any corpus. Clear losses: OHR-Bench finance, page, 1,000 words 0.7306 to 0.7115; OHR-Bench
all, page, 0.7952 to 0.7893; UDA-QA, page, 0.6101 to 0.6036. Gains: MRR on UDA-QA span +0.0044
and OHR-Bench manuals region +0.0064. On seven papers, 19 false headings are gone from three of
them (two real ones come back clean) and four papers do not change. **Kept** because a wrong
section name is wrong in every citation after it, not for retrieval.

## Stage 42 -- Text that was in the PDF but lost or garbled (2026-12-24)

**Changed.** Three separate causes, found on the olmOCR order pages.
1. An ICC colour profile without `/N` made pdfminer reject the file. It now counts as RGB.
   Only our own page interpreter does this; pdfminer itself is not patched.
2. `attach_scripts`: a small character drawn right after a bigger one, and touching it, takes
   that character's row. A script over or under another one (small fractions, `x_i^2`) is left
   as it was, because on one row the two would interleave.
3. Type 3 fonts whose own matrix flips the glyph back upright are no longer called mirrored,
   and take their height from the font's glyph box.

**Order tests** (tuned on "tune"; "held" scored once, at the end).

| | tune (375) | held (372) |
|---|---|---|
| 0.6.0 | 0.792 | 0.871 |
| with fixes 1 and 3 | 0.853 | not run |
| with all three | 0.875 | 0.892 |
| PyMuPDF4LLM | 0.832 | 0.860 |
| the PDF's own text stream | 0.856 | 0.850 |

Tune: +15 tests from the crash, +8 from Type 3, +8 from scripts, none lost. Held: +9, -1 (a
physics page where some subscripts still fall off their row).

**Other public sets**, 0.6.0 to now. OmniDocBench paragraphs intact 1,571 to 1,570 of 1,632;
neighbours in order 1,565 both. Rows kept: FinTabNet 263 of 283 both, ICDAR 2,294 of 2,458 both.

**Retrieval** (Actions run 51562755450, 0.6.0 against cd59b73, all questions, interval by document).

| | recall, 1,000 words | recall, 2,000 words |
|---|---|---|
| OHR-Bench span (3,558) | +0.001 [-0.000, +0.003] | +0.002 [+0.000, +0.004] |
| OHR-Bench region | +0.000 [-0.001, +0.002] | +0.001 [-0.002, +0.005] |
| OHR-Bench page | +0.001 [-0.001, +0.004] | +0.000 [-0.002, +0.002] |
| FinanceBench span and region (150) | 0 | 0 |
| FinanceBench page | -0.005 [-0.021, +0.006] | 0 |
| UDA span (745) | -0.005 [-0.015, +0.003] | -0.003 [-0.010, +0.004] |
| UDA region | -0.006 [-0.016, +0.005] | +0.006 [-0.005, +0.017] |
| UDA page | -0.009 [-0.019, +0.001] | +0.004 [-0.004, +0.013] |
| MMLongBench page (490) | -0.006 [-0.015, +0.002] | -0.003 [-0.010, +0.002] |

So retrieval does not move: this is a text-quality fix. Of many slices, a few exclude zero.
UDA questions with evidence on 2+ pages gain (region +0.014, page +0.013 at 2,000 words);
MMLongBench chart questions lose (-0.010 at 1,000 words). Not corrected for their number.

UDA coverage falls from 0.842 to 0.833. The reference is raw pdfplumber text, which has "H"
and "2" where we now have "H2". On 16 UDA papers the letters and digits in our blocks went
from 580,963 to 581,274, so no text was dropped there.

**Time.** Median per document 1.02 to 1.04 times 0.6.0 on the four corpora.

**Kept**, all three.

**Not solved.** Stacked scripts; Type 3 fonts without a character map (gibberish or empty);
"(cid:12)" for "fi" in old TeX fonts; line numbers in the margin mixed into the text.

## Stage 43 -- Tables without ruled lines (2026-12-24)

**Problem.** Tables were found from ruled lines only. Filings and many papers rule little or
nothing, so their tables were read as prose. Two older defects were next to it: a text block
that overlapped a table was dropped, and a table's words could also appear in a text block.

**What changed.** A table is a run of consecutive rows inside one reading region whose words
fall into a label column and number columns, so finding one cannot move or lose a word. A
run needs at least three data rows, mostly numbers. Header rows, section headings and wrapped
labels are added from the rows around it. Each word is in the text flow or in one table. The
chunk text is the page's own rows; the grid is in `Document.tables` and Markdown.

**Structure.** FinTabNet, ICDAR 2013 and tableless pages, split by document. Thresholds were
chosen on the tuning half. The held-out half was scored once per version.

| | tuning, before | tuning, after | held out, before | held out, after |
|---|---|---|---|---|
| FinTabNet tables | 115 | 115 | 122 | 122 |
| precision / recall at IoU 0.5 | 0.308 / 0.035 | 0.685 / 0.887 | 0.500 / 0.090 | 0.642 / 0.779 |
| cell adjacency F1, end to end | 0.013 | 0.824 | 0.083 | 0.766 |
| cell adjacency F1, gold box | 0.026 | 0.879 | 0.095 | 0.858 |
| ICDAR 2013 tables | 101 | 101 | 57 | 57 |
| precision / recall at IoU 0.5 | 0.578 / 0.663 | 0.933 / 0.960 | 0.738 / 0.544 | 0.790 / 0.860 |
| cell adjacency F1, end to end | 0.525 | 0.917 | 0.492 | 0.836 |
| cell adjacency F1, gold box | 0.409 | 0.918 | 0.334 | 0.849 |
| false tables, OHR-Bench | 9.0/100 of 67 | 0.0 | 12.6/100 of 87 | 1.1 |
| false tables, olmOCR | 35.7/100 of 28 | 0.0 | 34.2/100 of 38 | 5.3 |
| false tables, OmniDocBench | 18.0/100 of 100 | 3.0 | 34.7/100 of 72 | 9.7 |

"Before" is 877a079 for tuning and 0404ca4 for held out. By their extracted cells, most
FinTabNet detections without a gold box look like tables that FinTabNet does not annotate;
the pages were not checked by eye.

**Text and order.** 359 OHR-Bench pages: words missing from chunks 393 to 3, and those three
are glued words that are now split. OmniDocBench multi-column sample (50 pages): intact 0.981
to 0.981, order 0.903 to 0.905. olmOCR sample (747 tests): text 0.809 to 0.807, chunks 0.803
to 0.801. All three were run on the code kept.

**Retrieval.** Change in recall at 2,000 words against 0.6.0, interval by document.

| | n | each table its own chunk, run 51540731410 | small tables in the text, run 51559438643 |
|---|---|---|---|
| OHR-Bench span | 3,513 / 3,558 | -0.005 [-0.013, +0.002] | -0.002 [-0.009, +0.005] |
| OHR-Bench region | 3,513 / 3,558 | -0.005 [-0.015, +0.005] | +0.000 [-0.008, +0.008] |
| OHR-Bench page | 3,513 / 3,558 | -0.001 [-0.011, +0.009] | -0.014* [-0.029, -0.001] |
| OHR academic region | 631 | -0.032* [-0.066, -0.002] | +0.003 [-0.017, +0.021] |
| OHR finance page | 736 | +0.011 [-0.025, +0.047] | -0.040* [-0.085, -0.009] |
| FinanceBench region | 150 | +0.070* [+0.006, +0.137] | +0.013 [-0.052, +0.079] |

Opening a table chunk with its caption, on 20 of those OHR-Bench documents (run 51553474301),
brings the academic loss to region -0.018 [-0.044, +0.006] and span -0.020 [-0.045, +0.002].
Finance span still loses 0.016* [-0.026, -0.005]. Keeping only captioned small tables in the
text (run 51562150592) scores like that, so it was dropped.

**Kept.** Detection, and every table as its own chunk opened by its caption or the 40 words
before it. It keeps the FinanceBench design at the cost of a small loss on OHR-Bench finance
span. **Not kept:** small tables in the text, repeated header rows in split tables (no gain),
and merging over page breaks (about 1 true continuation in 27 candidate pairs, 501 pages).

**The exact combination.** Run 51566190118 compares 0.7.0 with and without this stage (headings
and text fixes in both), four corpora, no failed document, parse time 1.01 to 1.03 times.
Change in recall at 2,000 words, interval by document:

| | n | without | with | change |
|---|---|---|---|---|
| OHR-Bench span | 3,558 | 0.808 | 0.802 | -0.006* [-0.011, -0.000] |
| OHR-Bench region | 3,558 | 0.787 | 0.783 | -0.004 [-0.011, +0.005] |
| OHR-Bench page | 3,558 | 0.887 | 0.891 | +0.004 [-0.005, +0.014] |
| OHR academic region | 631 | 0.614 | 0.588 | -0.026* [-0.044, -0.007] |
| OHR finance span | 736 | 0.629 | 0.613 | -0.016* [-0.027, -0.005] |
| OHR manual page | 676 | 0.956 | 0.946 | -0.011* [-0.022, -0.000] |
| FinanceBench span | 150 | 0.369 | 0.417 | +0.048 [-0.014, +0.113] |
| FinanceBench region | 150 | 0.321 | 0.398 | +0.077* [+0.023, +0.138] |
| FinanceBench page | 150 | 0.409 | 0.491 | +0.081* [+0.021, +0.145] |
| UDA-QA region | 745 | 0.727 | 0.725 | -0.002 [-0.020, +0.016] |
| MMLongBench-Doc page | 490 | 0.669 | 0.673 | +0.004 [-0.017, +0.025] |

**Limits.** The choice of chunk design was made on OHR-Bench documents of both halves. Known
misses: exhibit lists, tables of text without numbers, tables beside prose. Known false
tables: chart axes on slides, and equations.

## Stage 44 -- Which search `docstruct.rag()` uses (2026-12-24)

**Question.** Does the one-call search need an embedding model or a reranker? The same 0.6.0
chunks were ranked twelve ways on four corpora (`scripts/search_ab.py`, run 51553246037).
Documents were split in two halves by name. This is the half not used for choosing: recall at
2,000 words, `*` marks a by-document interval against `hybrid-minilm` that excludes zero.

| search | OHR region (1,987) | FinanceBench region (79) | FinanceBench page (79) | MMLongBench page (262) | UDA region (390) |
|---|---|---|---|---|---|
| hybrid-minilm (benchmark default) | 0.790 | 0.300 | 0.393 | 0.672 | 0.728 |
| BM25, split on spaces | 0.834* | 0.240 | 0.215* | 0.640 | 0.676* |
| **BM25, split into words** | 0.868* | 0.337 | 0.353 | 0.713* | 0.717 |
| MiniLM | 0.692* | 0.399* | 0.480 | 0.696 | 0.663* |
| potion (static vectors) | 0.717* | 0.233 | 0.252* | 0.663 | 0.698 |
| bge | 0.753* | 0.397* | 0.503* | 0.699 | 0.714 |
| MiniLM + BM25 | 0.807* | 0.402* | 0.502* | 0.731* | 0.737 |
| potion + BM25 | 0.821* | 0.277 | 0.308 | 0.704 | 0.732 |
| bge + BM25 | 0.836* | 0.360 | 0.417 | 0.740* | 0.740 |
| BM25, reranked | 0.811* | 0.407* | 0.478 | 0.744* | 0.775* |
| MiniLM + BM25, reranked | 0.811* | 0.439* | 0.552* | 0.759* | 0.778* |
| potion + BM25, reranked | 0.811* | 0.359 | 0.455 | 0.732* | 0.777* |

**Kept.** BM25 on whole words is the default: no method beats it on every corpus, it needs no
model, and a search takes milliseconds. `rerank=True` is optional, because it helps on three
corpora and loses 0.057 on OHR-Bench region against BM25. The keyword half of `Retriever` now splits words
the same way.

**Limits.** OHR-Bench questions were written by a model from the page text and share its words,
which favours BM25. FinanceBench is still poor with every method. The published leaderboards use
the split on spaces. The effect on other tools was not measured.

## Stage 45 -- Chunk sizes for `docstruct.rag()` (2026-12-24)

**Problem.** An LLM answered held-out questions from `rag()` prompts no better than from plain
PyMuPDF text cut into 400-word windows (58 of 100 against 60 and 61, two blind gradings; a first
grading that judged each answer alone said 55 against 63 and marked equal answers differently).
In the misses, two or three chunks of 800 to 900 words filled the 2,000-word prompt.
`MAX_CHUNK_TOKENS` did not bound them, because one long block was never cut.

**What was compared.** Same blocks, BM25 and word budget; chunk sizes as minimum/maximum words,
"split" cutting long blocks at line ends (`SPLIT_BLOCK_WORDS`). `scripts/chunk_size_ab.py`, run
51571157214. Held-out half, recall at 2,000 words, `*` = interval by document against 200/500
excludes zero.

| chunks | OHR span | OHR region | FinanceBench region | FinanceBench page | MMLongBench page | UDA region | UDA page |
|---|---|---|---|---|---|---|---|
| 200/500 | 0.828 | 0.861 | 0.331 | 0.424 | 0.725 | 0.717 | 0.824 |
| 200/500, split 200 | 0.830* | 0.865 | 0.351 | 0.415 | 0.731 | 0.731 | 0.856* |
| 100/350, split 100 | 0.826 | 0.868* | 0.364 | 0.430 | 0.777* | 0.765* | 0.900* |
| 100/250 | 0.829 | 0.868* | 0.366 | 0.435 | 0.755* | 0.746 | 0.860* |
| 100/250, split 100 | 0.827 | 0.870* | 0.406* | 0.482* | 0.789* | 0.768* | 0.918* |
| **50/150, split 50** | 0.824 | 0.865 | 0.420* | 0.489* | 0.824* | 0.747 | 0.945* |
| 100/250, split 100, titles searched | 0.827 | 0.870* | 0.414* | 0.477 | 0.794* | 0.776* | 0.915* |
| PyMuPDF, 400 words | 0.838* | 0.884* | 0.344 | 0.361 | 0.678* | 0.705 | 0.751* |

Questions with evidence on 2+ pages, 200/500 to 50/150: MMLongBench page 0.640 to 0.744*, UDA
page 0.797 to 0.942*, UDA region 0.710 to 0.696.

**Kept.** 50/150 with long blocks cut at 50 words, for `rag()` only (`RAG_CHUNKS`): the best of
the six on the tuning half. `parse()` keeps 200/500, which suits a retriever that takes five
chunks. **Not kept:** searching section titles, which changed nothing clearly.

**Limits.** PyMuPDF windows still lead on OHR-Bench text (span and region). Page scores credit
every page a chunk touches, which can favour many small chunks; region scores gain less.

**Correction.** Earlier stages, the README and the paper call the OHR-Bench questions
human-written. OHR-Bench (arXiv:2412.02592, section 3.2) says GPT-4o wrote them from
the page content, and that models and then the authors checked them. No score changes. The
README is corrected; the paper is not.

## Stage 46 -- Do the answers get better? (2026-12-24)

An LLM (codex CLI) answered questions from `rag()` prompts and from the same prompts built on
plain PyMuPDF text, 400-word windows, with the same search and 2,000 words. Held-out documents
of OHR-Bench and MMLongBench-Doc, no question used twice. A second pass of the same model graded
all answers to a question together, without names and in random order, twice.

| test | questions | DocStruct | PyMuPDF | |
|---|---|---|---|---|
| 0.7.0 without tables, 200/500 | 40 | 26 | 29 | older grading, each answer alone |
| with tables, 200/500 | 100 | 58, 58 | 60, 61 | interval includes zero |
| with tables, 50/150 (`rag()` now) | 135 | 96, 103 | 96, 97 | +0.022 [-0.019, +0.063] |
| with tables, 100/250 | 135 | 98, 98 | 96, 97 | +0.011 [-0.037, +0.059] |

FinanceBench, in two runs. The first sent five questions a call: 66 and 68 of 150 against 62 and
68 (reranked 61 and 68). In it the model swapped the answers of two neighbouring questions, which
may also have touched the rows above. The second sent one question a call and added longer
prompts. It stopped at 116 of 150 when the account's quota ran out, before any grading; two other
models then graded the answers blind and agreed on 462 of 464.

| 116 questions, 61 filings | DocStruct | PyMuPDF | difference |
|---|---|---|---|
| 2,000 words | 64, 65 | 60, 60 | +0.039 [-0.030, +0.104] |
| 6,000 words | 73, 74 | 76, 76 | -0.022 [-0.074, +0.036] |
| all evidence pages in the prompt, 2,000 / 6,000 | 61 / 85 | 48 / 69 | |

6,000 words against 2,000: DocStruct +0.078 [+0.014, +0.145], PyMuPDF +0.138 [+0.084, +0.194].
**Kept:** `RAG_MAX_WORDS` goes from 2,000 to 6,000. More of the right pages did not mean more right
answers: a page counts as found when one small chunk of it is there, often not the table.

Without the document the model answered 0 of 40. **Reading:** no measured difference in answers
on any corpus, so none is claimed. On OHR-Bench both are near 87%. DocStruct prompts are
about 5% longer, because more passages carry a citation line.

## Stage 47 -- Every tool against 0.7.0 (2026-12-24)

**OHR-Bench.** Six tools and `parse()` chunks, 95 documents, 3,558 questions, no failures, run
51576511747 (`reports/leaderboard/0.7.0.json`). The other tools reproduce their earlier scores
within 0.003. DocStruct goes from 0.705 to 0.715 (span), 0.657 to 0.664 (region) and 0.724 to
0.747 (page) MRR, and now leads pymupdf4llm under span too (+0.016 [+0.003, +0.030]). At 2,000
retrieved words it ties unstructured under span and region, and docling, unstructured, langchain
and llamaindex are ahead under page.

**Order tests.** 747 olmOCR-bench tests on the merged code, run 51585230452: 0.872 on tuning pages
and 0.892 on unseen ones. On unseen pages the lead is clear over unstructured (+0.078) and
docling (+0.089), not over pymupdf4llm (+0.032 [-0.007, +0.069]) or the PDF's own order (+0.043
[-0.006, +0.095]).

## Stage 48 -- pymupdf4llm's own section chunker (2026-12-25)

**Problem.** Every comparison scored pymupdf4llm as one chunk per page. Version 2.1, the one
benchmarked, already had `to_chunks()`: layout-aware chunks with section path, pages and boxes.
An outside review pointed at it. The adapter `pymupdf4llm_chunks` uses its defaults (at most 400
tokens) with OCR off, like the other tools. On two documents it keeps over 99% of the words.

**Result** (run 51669060321, 95 documents, 3,558 questions, no failures; DocStruct and the page
chunks reproduce Stage 47 exactly). Version 2.3; 2.1 is within 0.003 of it. Lead of DocStruct,
95% interval by document:

| | mode | DocStruct | to_chunks | lead |
|---|---|---|---|---|
| MRR | span | 0.715 | 0.650 | +0.065 [+0.050, +0.081] |
| MRR | region | 0.664 | 0.603 | +0.061 [+0.036, +0.085] |
| MRR | page | 0.747 | 0.755 | -0.008 [-0.028, +0.012] |
| recall, 1,000 words | span | 0.746 | 0.747 | -0.001 [-0.019, +0.017] |
| recall, 1,000 words | region | 0.699 | 0.706 | -0.007 [-0.042, +0.029] |
| recall, 1,000 words | page | 0.793 | 0.903 | -0.109 [-0.133, -0.085] |
| recall, 2,000 words | span | 0.802 | 0.773 | +0.029 [+0.011, +0.047] |
| recall, 2,000 words | region | 0.783 | 0.734 | +0.049 [+0.013, +0.085] |
| recall, 2,000 words | page | 0.891 | 0.950 | -0.059 [-0.076, -0.044] |

Section boundaries, 122 PMC papers, version 2.1, WindowDiff / Pk (lower is better): DocStruct
0.4315 / 0.3348, page chunks 0.4771 / 0.4447, `to_chunks()` 0.7671 / 0.5478. It makes 76 chunks a
paper against our 30, and both scores punish extra boundaries.

**Reading.** The span and region leads and the section result hold. The lead at equal words
depends on the budget: gone at 1,000 words. An 18-document trial before this run showed a tie at
2,000 words; the full set does not. Not rerun with `to_chunks()`: reading order, embedder sweep.
**Kept.** Measurement only; no pipeline change.

## Stage 49 -- Scanned pages through a replaceable OCR engine (2026-12-25)

**Change.** `extraction_backend` takes "paddleocr" (PP-OCRv5 mobile through onnxruntime),
"tesseract" or a function that returns words. `docstruct/ocr.py` levels the page, finds rules,
pictures and checkboxes in the image, and puts the words on the page as characters, so every later
stage works as on a digital page. A page is read only when it has no text, unreadable text or a
large picture without text. The contract changes: no LLM, and no model on a digital page.

**Devanagari.** 25 images per language, share of characters right:

| | English | Hindi | Marathi | Nepali | Sanskrit | Tamil | Telugu |
|---|---|---|---|---|---|---|---|
| PaddleOCR | 0.844 | 0.369 | 0.423 | 0.352 | 0.419 | 0.805 | 0.794 |
| Tesseract | 0.923 | 0.819 | 0.762 | 0.899 | 0.368 | 0.769 | 0.688 |

Run 51694163667. Urdu gets 0.144 with Tesseract. Tesseract with its own threads took over 40 minutes
on a runner for what `OMP_THREAD_LIMIT=1` does in 5. Both engines give the same chunks in two
separate processes on a two-page scan.

**Two faults found on simulated scans** (4 documents, 3 pages each, up to 2 degrees of skew, noise;
gold is our own parse of the digital page, so this measures agreement, not truth):
- A loose word box takes in slivers of the rows above and below or a rule. A type size of 64 for
  a line of 20 made rows overlap and mixed their words. The tallest band of ink is measured now.
- The page's usual stroke was a median over lines, so the cells of a table outvoted the prose and
  bold headings vanished. It is weighted by words now.

| | headings before | after | tables before | after |
|---|---|---|---|---|
| Tesseract | 0.713 | 0.960 | 0.842 | 0.912 |
| PaddleOCR | 0.703 | 0.893 | 0.861 | 0.861 |

The first fault came in with the figure commit and no suite caught it; the simulated scans did.

## Stage 50 -- Chunks for eight kinds of documents (2026-12-25)

**Change.** Running headers, footers and page numbers are labelled `furniture`. Tables join over any
number of pages, split between rows with the header repeated, and take their footnotes. Figures
keep the words drawn on them. A slide is a chunk. Form fields, checkboxes and pinned notes are
read. Chunks carry `contains` and `refers_to`, and `records()` gives pages, section and regions.

**Data.** `datasets/registry.json` pins OmniDocBench, DocLayNet, FUNSD, PubTabNet, FinTabNet and an
Indian-language OCR set; only sampled pages are fetched. `scripts/score_types.py` scores them on
Actions against a base commit. The thresholds were chosen while looking at some of these pages.

**Retrieval ablations** (OHR-Bench 3,558 questions, UDA 745):

| Turned off | Result | Decision |
|---|---|---|
| splitting long tables by rows (51691962937) | no difference at top 5, splitting +0.002 span at 1,000 words | kept |
| removing furniture (51691973261) | page Recall@5 +0.011 (p=0.0001), span +0.006 (p=0.001) | changed: a running header stands once in a chunk, page numbers go |
| labels on figures (51694415294) | span MRR +0.004 (p=0.009), nothing else | kept, a loss we accept to keep chart words with their caption |
| chunks for figures without a caption (51694424501) | no difference | kept |
| caption distance 100 for 40 (51694433974) | mixed, small | 40 kept |

Reading order on olmOCR-bench: 662 of 747 (0.886), run 51694821444.

**Scores by kind**, first OCR version (9e638fb) against 94f1b91, run 51696899854. The table is in
`README.md`. Tesseract on the 140 scans: order 0.683 to 0.697, headings 0.386 to 0.500, captions
0.205 to 0.281 (not significant), table cells 0.368 to 0.388 (not significant).

**Losses.** Forms: words kept in chunks 0.912 to 0.892, answer right after its question 0.474 to 0.460
(not significant). Tesseract on Indian languages: characters 0.689 to 0.684. Parsing takes 5 to 20%
longer. **Still weak:** words inside figures (0.129), captions on scans, forms without colons.

**Retrieval against 0.7.1** on digital PDFs, run 51696899996 (one UDA shard rerun after a network
error, no failed documents). Difference with 95% interval by question:

| | questions | measure | 0.7.1 | now | difference |
|---|---|---|---|---|---|
| OHR-Bench | 3,558 | MRR, span | 0.715 | 0.714 | -0.001 [-0.008, +0.006] |
| | | MRR, region | 0.664 | 0.677 | +0.013 [+0.005, +0.021] |
| | | MRR, page | 0.747 | 0.753 | +0.006 [-0.003, +0.014] |
| | | recall at 1,000 words, region | 0.699 | 0.723 | +0.024 [+0.015, +0.032] |
| | | recall at 1,000 words, page | 0.793 | 0.812 | +0.019 [+0.009, +0.028] |
| UDA | 745 | MRR, span | 0.591 | 0.580 | -0.010 [-0.028, +0.007] |
| FinanceBench | 150 | MRR, page | 0.337 | 0.306 | -0.032 [-0.068, +0.003] |
| MMLongBench | 490 | MRR, page | 0.458 | 0.450 | -0.008 [-0.030, +0.013] |

**Reading.** OHR-Bench gains; the other three move down a little in MRR, none significantly. The
FinanceBench figure is the one to watch.

## Stage 51 -- DocStruct against other tools, rules set before the run (2026-12-25)

**Why.** Stage 50 compared DocStruct only with its own first version, on pages that its thresholds
were chosen on. Two outside reviews of the plan (Antigravity, GPT) shaped the rules.

**Pages.** None was used for tuning; no other page of a sampled document either, where the dataset
names it. OmniDocBench gives most pages a random name, so for those only the page is excluded.
Manuals come from the training split of DocLayNet, because the other splits hold 2 and 7 manuals.
Docling and unstructured use layout models trained on DocLayNet, which can only help them.

**Tools**, at their documented defaults with OCR on, no LLM: Docling, unstructured `hi_res`,
PP-StructureV3, pymupdf4llm. For Indian languages Docling runs with Tesseract, and EasyOCR is
added. The bare OCR engines are shown as a floor. MinerU and Marker are left out: too slow on 4
CPU cores. DocStruct is the code of 2a0b613 and is not changed during the test.

| Kind | Decides | Guard |
|---|---|---|
| 1 Scanned | how much of picked passages can be read, 98 old scans (olmOCR-bench) | word F1, pages made crooked and noisy |
| 2 Tables | TEDS, 160 table crops, half with merged cells | cell tests of olmOCR-bench on real pages |
| 3 Manuals | word F1 of headings | paragraphs whole in one chunk |
| 4 Forms | answer right after its question (FUNSD) | word F1 |
| 5 Reports with figures | word F1 of captions | words in figures kept |
| 6 Magazines, newspapers | pairs of passages found in the right order | headers and footers left out |
| 7 Presentations | word F1 of titles | ordered pairs |
| 8 Mixed | ordered pairs | word F1 |
| Indian languages | 1 - character error rate, 15 languages, 40 text blocks each | word F1 |

**Verdict.** Paired difference on pages both tools finished, bootstrap over documents, 95% with
Bonferroni for the number of tools. Ahead or behind only when the interval lies beyond 0.02;
level when it lies within; else unclear. Failures are counted apart.

**Changed after the smoke runs, before the full run.** OmniDocBench pages with Chinese text are
out, though labelled English. Pages with a display formula get no word F1, since the gold has no
plain text for it. Docling needs `onnxruntime`, PP-StructureV3 needs `tokenizers<1` and oneDNN off;
without these both fail on every page. For Indian languages PP-StructureV3 gets its newer (v5) reader and
no page flattening: its default garbled a Hindi test page. On scans with very
large pages it ran out of memory even with 31 GB, so it gets those at 2400 pixels. A page that
still runs out counts as failed.
The limit per page went from 300 to 900 seconds, since that tool came close to it on Kaggle, where its
old scans run; its seconds per page there are not comparable.

**Generated PDFs** cover what no dataset labels: tables over pages, warnings with their step,
fillable forms, a chunk per slide, chart words. We wrote them, knowing what DocStruct does, so
they are listed apart and decide nothing.

**Results.** Score on the deciding measure, and where DocStruct stands against that tool. Full
report: `reports/compare_tools.md`.

| Kind | DocStruct | Docling | unstructured | PP-StructureV3 | pymupdf4llm |
|---|---|---|---|---|---|
| 1 Scanned | 0.710 | 0.741 unclear | 0.459 ahead | 0.663 unclear | 0.564 ahead |
| 2 Tables | 0.591 | 0.746 **behind** | 0.328 ahead | 0.563 unclear | 0.353 ahead |
| 3 Manuals | 0.720 | 0.890 **behind** | 0.790 unclear | 0.792 unclear | 0.862 **behind** |
| 4 Forms | 0.617 | 0.542 ahead | 0.460 ahead | 0.555 unclear | 0.456 ahead |
| 5 Reports with figures | 0.483 | 0.782 **behind** | 0.679 **behind** | 0.554 unclear | 0.609 unclear |
| 6 Magazines | 0.778 | 0.863 **behind** | 0.844 unclear | 0.826 unclear | 0.551 ahead |
| 7 Presentations | 0.654 | 0.762 unclear | 0.574 unclear | 0.681 unclear | 0.460 unclear |
| 8 Mixed | 0.848 | 0.882 unclear | 0.887 unclear | 0.741 ahead | 0.793 unclear |
| Indian languages | 0.688 | 0.714 unclear | 0.729 unclear | 0.618 unclear | 0.655 unclear |

EasyOCR on Indian languages: behind on characters (-0.080 on its 360 blocks), ahead on whole words
(+0.104). It has no model for 4 of the 15 languages and crashed on every Tamil and Sanskrit block.

**Guards that disagree.** Cell tests on real table pages: behind Docling (0.583 against 0.782) and
PP-StructureV3 (0.723). Headers and footers kept out of magazines: 0.474, behind Docling 0.859,
PP-StructureV3 0.925 and unstructured 0.739. Words in figures: ahead of PP-StructureV3 and unstructured.

**Reruns.** PP-StructureV3 ran out of time at 300 s on many pages, so those ran again at 900 s. 15 of 87
mixed pages, 2 made scans and 1 table page still did not finish, and 1 old scan ran out of memory. The
lead on mixed pages holds if the 15 lost pages score like its other pages; if all 15 were perfect it
would be unclear. Before the reruns it read "unclear" too, with 43 pages lost. Its runs are split over
Actions and Kaggle, so its seconds per page are rough (about 30 to 215, DocStruct 0.1 to 5).

**What the bare engines show.** For Indian languages plain Tesseract gets 0.737 of the characters
right and DocStruct with Tesseract 0.657 (all 15 languages). DocStruct drops text that the engine had
read, worst in Bengali (0.848 to 0.690) and Sanskrit (0.451 to 0.243). On mixed pages the order of plain
Tesseract is also better than ours (0.910 against 0.848). On old scans plain PaddleOCR and DocStruct
are level.

**Limits.** 42 slides are too few to settle anything. Paragraphs whole in one chunk favours large
chunks, and ours are about twice as long as the others'. The Indian pages are text blocks, not whole
pages. PP-StructureV3 reads 8 of the 15 languages; its row and difference cover those only.

**Next.** The text lost in Indian languages first, since the engine already reads it; then headers and
footers in magazines, captions, headings of manuals, tables with merged cells.

## Stage 52 -- Indian words that OCR is unsure of are kept (2026-12-25)

**Why.** In Stage 51 plain Tesseract got more characters right than DocStruct with Tesseract.
`read_page` dropped every word below a confidence of 0.5, a value nobody had measured. In Indian
scripts Tesseract is unsure of words that it reads almost right. Word F1 hid the loss, since those
words are rarely right to the last sign.

**What.** `OCR_MIN_CONFIDENCE_INDIC = 0.0` for words with a letter of an Indian script or of the script
of Urdu. Other words keep 0.5.

**Chosen on** 150 tuning images, characters right by cutoff for all words: 0.0 0.684, 0.1 0.667, 0.2 0.665,
0.3 0.644, 0.4 0.629, 0.5 0.618; plain Tesseract 0.688. With the cutoff by script: 0.673.

**Held-out blocks** (600, Actions 51814819862): characters 0.688 to 0.742 (+0.054 [+0.045, +0.063]),
word F1 0.640 to 0.643 (level). Bengali 0.690 to 0.804, Sanskrit 0.243 to 0.433. All 14 languages other
than English gain or stay; no English block, form or old scan changed (257 pages, both engines). Against the
other tools: ahead of PP-StructureV3 and pymupdf4llm, was unclear; EasyOCR unclear (-0.042), was behind. With
PaddleOCR alone characters go 0.582 to 0.595 and word F1 0.495 to 0.487.

**Noise.** Worst case: 36 English pages with pictures, read as Hindi and English. Words in the wrong
script go from 79 to 180 of about 17,300. Pictures found do not change, tables go from 12 to 16.
Real Indian pages with pictures are not tested, since no labelled ones are at hand.

The held-out scores are what pointed to this bug, so these blocks are no longer fully unseen.

**Kept.**

## Stage 53 -- headers and footers of one and two pages (2026-12-26)

**Why.** Stage 51: 0.474 of the header and footer words of magazines were kept out of the text, Docling
0.859. With fewer than three pages nothing repeats, so only the rules for a lone page decide. On tuning
pages the misses were lines of more than 10 words, lines a little taller than the text, and, in 35 cases,
a header that the reader had joined to the block of text below it.

**What.** On documents under `FURNITURE_MIN_PAGES` pages: a first or last line with a page number is
split off its block; longer lines with a publication number, or a date and another number, count; a line
that reads as a sentence stays. Longer documents take none of the new rules.

**Chosen on** 100 tuning pages: kept out 0.436 to 0.825 on scans, 0.740 to 0.989 on digital pages, text
lost unchanged (0.0001 and 0.0007).

**Held-out pages** (1,018, PaddleOCR, Actions 51830299101 and 51830370604), share kept out:

| Pages | before | now | difference | Docling |
|---|---|---|---|---|
| Magazines | 0.474 | 0.656 | +0.182 [+0.051, +0.320] | 0.859 |
| Mixed | 0.460 | 0.643 | +0.183 [+0.103, +0.273] | 0.943 |
| Made scans | 0.411 | 0.675 | +0.265 [+0.183, +0.349] | 0.956 |
| Manuals | 0.756 | 0.804 | +0.048 [+0.018, +0.085] | 0.961 |
| Slides | 0.038 | 0.175 | +0.137 [+0.000, +0.333] | 0.426 |
| Reports | 0.667 | 0.685 | +0.018 [-0.053, +0.090] | 0.890 |

No other measure moves clearly. The largest drops are headings of mixed pages (0.616 to 0.605) and their order
(0.848 to 0.841), both within the margin of error. Still clearly behind Docling.

**Known loss.** A heading such as "50 Years of Innovation" at the edge of a page looks the same as
"44 Running Title" and goes out. Protecting such headings as well was tried: magazines fell to 0.555,
so it was dropped. Of 14 made-up lines that must stay in the text, 5 are thrown out, 4 of them also before
this change: a numbered section marked as text, the date line of a letter, an address, a closing line.

These held-out pages have now been scored for several candidates, so they are no longer fully unseen.

**Kept.**

## Stage 54 -- a wrong gold table, more headings, more captions (2026-12-26)

**Correction to Stage 51.** Our reader of the PubTabNet gold took `<thead>` for a cell, so every such gold table was
shifted by one cell, for all tools alike. TEDS on `tables_crops` again, same 160 tables, same code of DocStruct (Actions
51844848756): Docling 0.902 (was 0.746), DocStruct 0.708 (0.591), PP-StructureV3 0.689 (0.563), pymupdf4llm 0.433
(0.353), unstructured 0.388 (0.328). The order stays, the distance to Docling grows from 0.155 to 0.195.

**Headings.** Bold fonts of LaTeX count as bold. On digital pages: section numbers in bold or italic at any width, small
bold capitals over the text, letters of an index, names of commands; lines of a table of contents and code prompts do not
count.

**Captions without a number.** Text under, over or beside a photo, names under portraits, titles on top of charts. A page
that numbers its captions is left alone. Lines read by OCR differ in height, which first made one-line captions out of
newspaper articles; false links on 40 scanned pages went from 33 to 13 with the same 8 right ones.

**Word F1, before and after.** Hidden pages were not looked at while the rules were made.

| Pages | headings, tuning | headings, hidden | captions, tuning | captions, hidden |
|---|---|---|---|---|
| Papers (100 and 80) | 0.638 to 0.954 | 0.390 to 0.793 | 0.902 (same) | 0.873 (same) |
| Manuals (93 and 108) | 0.778 to 0.833 | 0.959 (same) | 0.348 (same) | 0.771 (same) |
| Annual reports (62 and 36) | 0.418 to 0.510 | 0.510 to 0.515 | 0.065 to 0.468 | 0.029 to 0.511 |
| Annual reports (20 and 23) | 0.604 to 0.627 | 0.480 to 0.511 | 0.182 to 0.550 | 0.044 to 0.490 |
| Magazines, scanned (40 and 60) | 0.492 to 0.491 | 0.516 (same) | 0.057 to 0.287 | 0.036 to 0.087 |

Text lost: unchanged on all sets (word F1 within 0.0002). No interval was computed for these pages.

**Retrieval** (Actions 51847322398, before the caption fix for scans, which digital pages do not use). MRR and Recall@5: no
clear change on OHR-Bench, FinanceBench, UDA-QA or MMLongBench-Doc in any mode. Recall within 1,000 words rises on OHR-Bench
(span +0.005 [+0.002, +0.008], page +0.005 [+0.001, +0.009]) and on UDA-QA pages (+0.014 [+0.003, +0.026]). One slice
falls: MRR of OHR-Bench manuals under span, 0.802 to 0.787 (-0.015 [-0.029, -0.001]; by document [-0.050, +0.008]).
More, smaller chunks: 5,967 to 6,377 on OHR-Bench.

**Tried and dropped.** Reading "demi" in a font name as bold (annual reports 0.604 to 0.577). Any change of font as a sign of a
heading. Large numbers such as "42%" as headings. Demanding another font for long captions (captions 0.631 to 0.607).

**Kept.**

## Stage 55 -- headings, headers and footers of scans (2026-12-26)

**Why.** On scans, headings were cut at the line wrap ("DEPARTMENT OF HOMELAND" / "SECURITY") or taken for text, a picture
box swallowed the page header above it, and the footer of a slide hung on its last paragraph.

**What.** Lines read by OCR with space above and below are judged together as a heading, by size, bold or capitals. A wide
strip at the edge of the page with words on it is no figure. White type on a dark band is measured on its negative and
counts as bold. A line at the page edge, one line height away from the text, is a block of its own (on scans only at the
bottom, since a form has its title at the top). Dated copyright lines are footers although they end in a full stop.

**Chosen on** 40 magazine and newspaper pages, 20 slides, 80 forms and the digital tuning pages. Headings of magazines 0.492
to 0.675, header words kept out 0.836 to 0.902; slides 0.773 to 0.807 and 0.471 to 0.807; manuals 0.806 to 0.861 kept out.
Most of the magazine gain is one publisher.

**Hidden pages**, OCR answers replayed, 95% interval by page:

| Pages | headings | header and footer words kept out | order |
|---|---|---|---|
| Magazines (60) | 0.516 to 0.553, +0.038 [+0.007, +0.071] | 0.656 to 0.702, +0.046 [+0.007, +0.098] | 0.777 to 0.779 |
| Slides (52) | 0.654 to 0.712, +0.058 [-0.001, +0.129] | 0.175 to 0.301, +0.126 [0.000, +0.303] | 0.933 to 0.924 |
| Mixed (87) | 0.605 to 0.684, +0.079 [+0.022, +0.154] | 0.643 to 0.749, +0.107 [+0.041, +0.180] | 0.839 to 0.842 |

Text lost: word F1 within 0.001 everywhere. Forms: 0.604 to 0.603 of the answers after their question. Headings of digital
papers fell from 0.793 to 0.780 (49 pages); not explained.

**Retrieval** (Actions 51856794620, digital PDFs, second attempt after a failed download): no clear change on OHR-Bench,
FinanceBench, UDA-QA or MMLongBench-Doc in any mode. Largest drop: FinanceBench region, recall within 1,000 words, 0.255 to
0.240 (-0.016 [-0.037, 0.000]).

**Tried and dropped.** Splitting the top line of a scan (titles of forms became headers). Not splitting double-spaced text at
the foot of a page: slides fell from 0.807 to 0.658 kept out. Such a paragraph can still break into blocks of one line.

**Kept.**

## Stage 56 -- merged cells, tables of words, and relations (2026-12-26)

**Tables.** After the correction in Stage 54 Docling stood at a TEDS of 0.902, DocStruct at 0.708. We dropped merged cells,
kept wrong levels of the header, and missed tables without numbers. Now `Block.table_spans` and `Block.header_rows` hold
the merged cells and the header, `Document.tables_html` writes them, spanning headers are matched to the columns under
them, and columns of words that keep their left edge are a table.

| Tables, OCR answers replayed | before | now |
|---|---|---|
| Tuning (160), TEDS | 0.754 | 0.877 |
| Hidden (200), TEDS | 0.735 | 0.811 |
| of these FinTabNet plain / merged | 0.755 / 0.726 | 0.874 / 0.819 |
| of these PubTabNet plain / merged | 0.769 / 0.691 | 0.818 / 0.735 |
| Hidden, F1 of merged cells | 0 | 0.440 |
| Hidden, right number of rows / columns | 0.580 / 0.770 | 0.675 / 0.815 |

The hidden gain (+0.076) is smaller than the one on tuning tables (+0.123): part of that was fitting. Other hidden pages do
not change, except that header words kept out fall from 0.697 to 0.659 on 26 pages of annual reports. The step 0.735 is the
code after Stage 53. 40,000 random tables gave no error and no overlapping spans.

**Still missed.** Tables that the search for columns cuts in two before they are looked at, exhibit lists numbered like
sections, section rows over the whole width in PubTabNet (its gold is not of one mind there).

**Relations.** `Document.structure()` and `docstruct run --format structure` give the elements (type, text, page, box,
order, list items with depth, table cells and spans, form fields) and relations between them: `section_of`, `caption_of`,
`refers_to`, `warns`, `next_step`. They are read from the finished blocks and change no parse. Checked by hand on one paper:
8 of 8 caption links are right. Not measured on labelled data: mentions, warnings and steps. False form fields
occur in papers ("Title: Subtitle").

## Stage 57 -- headings and page edges of digital reports (2026-12-26)

**Why.** In annual reports, headings in the size of the text were glued to the paragraph below, the title of a page was
thrown out as a header, and the name of the company or report at the edge stayed in the text.

**What**, on digital pages only. A short line in another face over a paragraph is a heading, and so are titles of two lines
that end in a colon. A heading at the top of a page stays, unless it stands very high in small type. Names with initials
over indented lines are a list of people. Lines with "annual report" and a number, company names at the edge, link
bars ("next page", "contents") and small print alone at the very top are headers or footers.

| Pages | headings, tuning | headings, hidden | kept out, tuning | kept out, hidden |
|---|---|---|---|---|
| Annual reports (62 and 36) | 0.510 to 0.625 | 0.515 to 0.504 | 0.808 to 0.868 | 0.697 to 0.710 |
| Annual reports (20 and 23) | 0.627 to 0.643 | 0.511 to 0.548 | 0.864 to 0.955 | 0.818 to 0.882 |
| Reports with figures (60) | 0.471 to 0.615 | not scored | 0.755 to 0.837 | not scored |
| Papers (100 and 80) | 0.954 (same) | 0.780 to 0.808 | 0.823 (same) | 0.617 (same) |
| Manuals (93 and 108) | 0.838 to 0.837 | 0.958 (same) | 0.861 (same) | 0.978 (same) |

The tuning gain on the first set does not carry over to hidden pages: that part was fitting. Text lost: none. Scans do not
change.

**Retrieval** (Actions 51860550449, third corpus round of the night, all documents). No clear loss. Clear gains: Recall@5 by page
on OHR-Bench +0.003 [+0.001, +0.005], recall within 2,000 words on UDA-QA +0.006 [+0.002, +0.011], MRR on MMLongBench-Doc
+0.009 [+0.000, +0.018]. FinanceBench leans down in Recall@5 (span -0.020 [-0.053, +0.010], region -0.027
[-0.060, +0.003]) and up within 1,000 words (page +0.027 [-0.003, +0.061]); 150 questions cannot settle it.

**Tried and dropped.** Any change of face as a heading (affiliations of papers). Taking every heading before a lower-case
line for text.

**Kept.**

## Stage 58 -- titles outside tables, ruled tables that were missed, and retrieval (2026-12-26)

**Why.** The table rules of Stage 56 lost on FinanceBench (Actions 51857871221): MRR by span 0.244 to 0.227
[-0.032, -0.005], recall by region within 2,000 words -0.025 [-0.048, -0.008]. With the new word tables switched off the loss
was half of that (51860006575). One cause: the search for header rows took titles ("Exhibit 5", the name of the company)
into the table. On pages of olmOCR-bench 12 of 28 tables were not seen at all.

**What.** A lone line centred over the table or at its left edge ends the search for headers. Touching pieces of a ruled
border are one line, a single boxed row under a header counts, and centred columns of words, codes and quantities
with units are columns.

| Tables | before | now |
|---|---|---|
| olmOCR-bench pages for tuning (28), cell tests | 0.411 | 0.612 |
| Tuning crops (160), TEDS | 0.877 | 0.876 |
| Hidden crops (200), TEDS | 0.811 | 0.816 |
| New tables on 403 digital tuning pages | | 0, so no false ones |

**Retrieval** of Stages 56 and 58 together against main (51866292647, all documents). UDA-QA gains: Recall@5 by page +0.007
[+0.002, +0.013], by span +0.005 [+0.001, +0.010]. OHR-Bench and MMLongBench-Doc are level, but recall by region within
1,000 words on OHR-Bench falls by 0.003 [-0.006, -0.000]. **FinanceBench still leans down**: MRR by span -0.010
[-0.029, +0.006], by region -0.014 [-0.035, +0.003]. That is not a clear loss, and 150 questions cannot show that it is none.
The title rule was found by reading one FinanceBench document (the Ulta earnings release, three of the lost questions), so
this corpus is no longer untouched for it.

**Also down.** Header words kept out on 26 hidden pages of annual reports: 0.710 to 0.697.

**Kept.**

## Stage 59 -- against other tools again, with MinerU (2026-12-26)

**What.** DocStruct at f1a2bcf on the held-out pages of Stage 51 (Actions 51869528645), beside the stored rows of the other tools
and MinerU 2.7.6 (pipeline backend, Kaggle GPU). `reports/compare_tools.md` has every measure.

| Deciding measure | Stage 51 | after Stage 56 | now | best rival |
|---|---|---|---|---|
| Scans, passages read | 0.710 | 0.711 | 0.711 | Docling 0.741 |
| Tables, TEDS | 0.708 | 0.759 | 0.759 | Docling 0.902 |
| Real tables, cell tests | 0.583 | 0.625 | 0.655 | Docling 0.782 |
| Manuals, headings | 0.720 | 0.751 | 0.742 | Docling 0.890 |
| Forms, answer after question | 0.617 | 0.613 | 0.613 | PP-StructureV3 0.555 |
| Reports, captions | 0.483 | 0.658 | 0.658 | Docling 0.782 |
| Magazines, order | 0.778 | 0.779 | 0.779 | MinerU 0.866 |
| Magazines, headers kept out | 0.656 | 0.702 | 0.702 | MinerU 0.964 |
| Slides, headings | 0.654 | 0.712 | 0.712 | Docling 0.762 |
| Mixed pages, order | 0.848 | 0.842 | 0.842 | unstructured 0.887 |

**Losses.** Headings of manuals fell by 0.009 between the two runs, which have Stages 57 and 58 between them. On 76 hidden pages of
other manuals (drawn after the merge) Stage 55 and 56 stand at 0.855, Stage 57 at 0.845, Stage 58 at 0.831; the last step is
one page, where a new table takes the heading. The hidden set used before the merge was mostly one IBM series at 0.958 and
could not show this. Merged cells fell from 0.484 to 0.469 with Stage 58. Forms and the order of mixed pages are slightly under Stage 51.

**A mistake of ours in the first MinerU run.** Its 2.7.6 output calls headers and footers `discarded`, which the adapter counted as
text: headers kept out came out at 0.07 to 0.29. Fixed before anything was published; now 0.63 to 0.98.

**Not in the table.** Marker 2.2.1 ran too, but its OCR (surya) is a generative model, so it stays out.

**Tried and not merged.** Bold lines and lines in a larger face as headings of manuals (branch `feat/manual-headings`): 0.837
to 0.890 on 93 tuning pages, 0.845 to 0.846 on 76 hidden pages of other documents, papers -0.004. That was fitting.

Captions beside photos and wide captions under signatures (branch `feat/report-captions`): 0.509 to 0.561 on 160 tuning
pages, but 0.481 to 0.464 on 160 hidden pages of other documents, and 0.490 to 0.437 and 0.511 to 0.471 on the older
hidden reports. Two rounds in a row gained only on tuning pages, so more rules from these pages will not help; the next step needs
more labelled documents.

## Stage 60 -- Marker added to the comparison (2026-12-26)

**What.** The stored rows of Marker 2.2.1 (surya-ocr 0.24, LLM option off, Kaggle GPU), left out in Stage 59, are now in
`reports/compare_tools.md` and the README. No tool was run again. Its OCR is a generative model, and both places say so.

| Deciding measure | DocStruct | Marker | verdict for DocStruct |
|---|---|---|---|
| Scans, passages read | 0.711 | 0.830 | behind |
| Tables, TEDS | 0.759 | 0.876 | behind |
| Manuals, headings | 0.742 | 0.755 | unclear |
| Forms, answer after question | 0.613 | 0.611 | unclear |
| Reports, captions | 0.658 | 0.252 | ahead |
| Magazines, order | 0.779 | 0.834 | unclear |
| Slides, headings | 0.712 | 0.792 | unclear |
| Mixed pages, order | 0.842 | 0.832 | unclear |

**Side effect.** The intervals are corrected for the number of tools, so one more tool widens them. Four verdicts became
"unclear" at the same scores: MinerU on headings of manuals (was behind), and three among the other measures. That is no
improvement of DocStruct.

**Kept.**

## Stage 61 -- Relations measured on labels of people, steps linked (2026-12-26)

**Labels.** `scripts/score_relations.py` compares `Document.structure()` with the XML that publishers give for 130 papers of PubMed
Central (section, caption, reference) and with the step lists of 75 iFixit guides (next step). Half of the documents were used
for tuning, the other half only scored the finished change. No model made a label.

**What.** "Step 3 -- Keyboard" over a photo was a caption, so no procedure started; it now starts one, and the instruction under it
is the step. Labels printed twice for weight ("SStteepp 33") are read too, without a change of the text. A smaller bold line right
under a heading is a heading of its own also where the gap between them is small.

| Hidden documents | before | after |
|---|---|---|
| next_step, F1, 35 guides | 0.051 | 0.857 |
| section_of, F1, 64 papers | 0.665 | 0.677 |
| caption_of, F1 | 0.799 | 0.799 |
| refers_to, F1 | 0.760 | 0.760 |

On the ten tuning papers section_of rose by 0.073, so most of that gain did not carry over. Hidden pages of papers, manuals and
reports have the same words, headings and captions as before.

**Limits.** The cautions of the guides are marked by an icon, mostly without a word, so `warns` cannot be judged on them.
Procedures of other publishers were not measured.

**Kept.**

## Stage 62 -- An optional layout model draws the blocks (2026-12-26)

**What.** `docstruct.parse(pdf, layout="heron")`, or `--layout heron`, lets Docling's Heron model (ONNX, Apache-2.0, 171 MB, fixed revision
and SHA-256) say which regions are headings, captions, tables, pictures and page furniture. Each word goes to one region by its
centre; words, their order and all later stages stay rules. The option is off by default, and without it the pipeline imports
neither the module nor onnxruntime. `layout` also takes a function.

**Where the rules stay in charge.** Inside form regions, on pages with many amounts of money (receipts, where the model is not even
run), and on pages that are one large photo. A first version that trusted the model there lost 0.18 on forms and 0.08 on receipts.

**Hidden pages, scored once with the model that ships.** They are not from DocLayNet, on which Heron was trained; its pages were left out.

Page scores are averaged over pages with a score for each measure.
We computed paired 95% intervals afterwards by resampling documents, except for the 64 papers, which have no intervals.

| Hidden set | Measure | Pages scored | Rules | With Heron | Change [95% interval] |
|---|---|---|---|---|---|
| 64 papers, publisher XML | section_of, F1 | — | 0.677 | 0.843 | — |
| | caption_of, F1 (loose rule, corrected in Stage 65) | — | 0.799 | 0.906 | — |
| | refers_to, F1 | — | 0.760 | 0.767 | — |
| M6Doc, 84 pages (60 magazine, 24 newspaper) from 38 issues | headings, F1 | 66 | 0.492 | 0.695 | +0.203 [+0.117, +0.286] |
| | captions, F1 | 47 | 0.244 | 0.567 | +0.323 [+0.134, +0.493] |
| | headers and footers kept out | 78 | 0.620 | 0.796 | +0.175 [+0.091, +0.275] |
| D4LA, 114 pages of letters and memos | headings, F1 | 102 | 0.401 | 0.581 | +0.180 [+0.119, +0.244] |
| | captions, F1 | 12 | 0.125 | 0.299 | +0.174 [-0.096, +0.449] unclear |
| | headers and footers kept out | 104 | 0.234 | 0.724 | +0.490 [+0.399, +0.575] |
| | table words, F1 | 19 | 0.466 | 0.464 | -0.002 [-0.116, +0.093] unclear |
| ChartQA, 86 pages | axis labels in the same chunk as the title | 14 charts | 0.277 | 0.349 | +0.071 [+0.000, +0.214] unclear |
| | value after label | 55 | 0.317 | 0.308 | -0.009 [-0.031, +0.005] unclear |
| XFUND, 63 pages of forms in 6 languages | answer after question | 63 | 0.506 | 0.497 | -0.009 [-0.026, +0.002] unclear |
| | question and answer in one chunk | 63 | 0.809 | 0.805 | -0.004 [-0.018, +0.009] unclear |
| CORD and SROIE, receipts | all | 61, 44 | same | same | 0 |

The number of words is the same on every set.

**Search, no general gain.** The first numbers were wrong. One of four OHR-Bench jobs was lost, so 23 of 95 documents
scored zero on both sides. The boxes also came from the larger Heron-101. The rerun used the model we ship
(`layout="heron"`) and finished all documents without failures.

Each pair goes from rules to Heron. Brackets give 95% intervals for the change by document. Bold marks clear changes.

| Measure | OHR-Bench | TAT-DQA | FinanceBench |
|---|---|---|---|
| Documents | 95 | 123 company reports | 84 |
| Questions | 3,558 | 1,722 | 150 |
| Span MRR | 0.714 to 0.712 [-0.011, +0.007] | **0.728 to 0.712** [-0.030, -0.003] | 0.231 to 0.225 |
| Region MRR | 0.678 to 0.675 [-0.014, +0.007] | **0.676 to 0.661** [-0.029, -0.002] | 0.208 to 0.223 |
| Page MRR | **0.757 to 0.770** [+0.002, +0.025] | 0.700 to 0.693 | 0.299 to 0.265 |
| Span Recall@5 | 0.804 to 0.797 [-0.013, +0.000] | No clear change | No clear change |
| Region Recall@5 | **0.808 to 0.796** [-0.021, -0.003] | No clear change | No clear change |
| Page Recall@5 | 0.905 to 0.908 | No clear change | No clear change |
| Words in the top five | 1,966 to 1,787 | | |
| Span recall within 1,000 words | 0.758 to 0.759 | No clear change | No clear change |
| Region recall within 1,000 words | 0.726 to 0.732 | No clear change | No clear change |
| Page recall within 1,000 words | **0.818 to 0.844** [+0.013, +0.040] | No clear change | No clear change |
| Evidence rows by span | 3,558 | 1,722 | 189 |
| Found in the top five | 80.4% to 79.7% | 86.5% to 85.7% | 36.5% to 34.4% |
| Ranked lower | 7.0% to 7.0% | 13.4% to 14.2% | 62.4% to 64.6% |
| Split across chunks | 0.8% to 0.8% | 0.1% to 0.1% | 1.1% to 1.1% |
| Lost by the parser | 0.1% to 0.1% | | |
| Answer missing from PDF text | 11.7% to 12.4% | | |

The last share can differ on the same PDFs because a question counts there only if no chunk holds the answer.
On a GitHub machine processing two documents at once, rules took 0.10 to 0.15 seconds per page and Heron took 0.87 to 1.31.

**Same output on every system.** The first comparison of 24 OHR-Bench documents on Windows and Linux failed: block positions
differed in all 10 papers, and one chunk in one of them. The model gave the same boxes for the same image, but a font that is missing from a PDF was
taken from the system, so the images differed. Pages are now drawn for the model with the fonts pdfium brings along. After that, text, section and
type of all chunks were the same on Linux, Windows and macOS; on macOS (ARM) some block positions differ at the first decimal of a point. The fix
changed none of 330 page images of 22 of the hidden papers, so their scores were not measured again.

**Speed.** About 2.1 s a page on a laptop CPU, from 2.7 with two pages in a batch and digital pages drawn at 160 dpi.

**Tried, not kept.** Skipping the model on pages of plain text left 56% of paper pages to the rules, but section_of on 20 tuning
papers fell from 0.893 to 0.786. No labelled scan showed it, because the rule never applied to scans. PP-DocLayoutV3 and V2 and our old YOLO
gained less than Heron, and so did correcting only the labels of our own blocks.

**Kept, off by default.**

## Stage 63 -- Right-to-left text and unmapped glyphs, found on random web PDFs (2026-12-27)

**Why.** The first run on 1,000 random PDFs of the SafeDocs web corpus (12,087 pages) had no crash and no timeout, but 26 files shared under half of their
words with pdfium's text. Two causes were ours: Arabic and Hebrew came out as seen on the page, with letters backwards, and glyphs without a Unicode
mapping came out as "(cid:123)" where pdfium reads them.

**What.** Lines with right-to-left characters are put in the order of reading by their bidi classes. Glyphs that pdfminer gives as "(cid:...)" take the
character that pdfium has at the same place; without a match they stay as they were. Other pages take the old path.

**Result.** 1,000 fresh files from ten other archives, share of pdfium's words found in our chunks:

| Files | Number | Before | After |
|---|---|---|---|
| Mostly Arabic or Hebrew | 6 | 0.219 | 0.853 |
| With "(cid:...)" in the text | 60 | 0.917 | 0.919 |
| All others | 812 | 0.975 | 0.975 |

No file got worse. Among the 812 others no word or chunk count changed. Six files are few, and one of them is still at 0.32.

**Reliability.** Over both samples 1,999 of 2,000 files ended in chunks, an empty result or our own error; one ran out of 4 GB of memory. OCR was off, so scans were empty.

**Kept.** Tried in the same round and not merged: joining letters set far apart. It glued real words and cost some files up to 44 points.

## Stage 64 -- "Figure 2A" and "Figs. 2 and 3" are links too (2026-12-27)

**Why.** On 69 tuning papers (PMC, XML as reference) 242 mentions of a figure or table had no link in the hybrid mode. 143 of them were parts with a capital letter, "Figure 2A", and
25 were lists or ranges. 56 of 59 wrong links were supplementary or appendix items that ended at the main figure with the same number.

**What.** A mention may end in a capital letter. A plural is read to its end: "Figs. 2 and 4-6" is four mentions. "Supplementary Figure 2" no longer points to Figure 2.
`structure()` and the `refers_to` metadata of chunks now use the same function; before, a chunk with "Figure 2a" had no link at all.

**Result.** `refers_to` on 64 held-out papers, F1. The new rule ran on the stored elements of the earlier runs; with the old rule this gives the stored links on 62 of the 64 papers with the layout model and on 63 with rules only.

| Mode | Before | After |
|---|---|---|
| Rules only | 0.760 | 0.910 |
| With the layout model | 0.764 | 0.932 (difference 0.108 to 0.235, 95% by paper) |

**Limits.** This is no advantage over Docling: the same rule on Docling's output reaches 0.948 (ours minus Docling's -0.037 to +0.003). Docling has no such links itself. All papers are English journal articles.

**Kept.** The text of chunks does not change.

## Stage 65 -- Links against Docling, strict scores and fair times (2026-12-27)

**Why.** The caption score only checked that a caption pointed to some figure or table, not to the right one, and the 64 papers had no intervals and no other tool.

**What.** `scripts/score_relations.py` now checks the number, the page and, for tables, the content. A caption cut into two blocks counts as one; this was
changed before any score of Docling was seen. The content of figures cannot be checked, because the XML has no positions. Docling 2.159.2 ran with its default settings.

**Result.** 64 held-out PMC papers, F1. Intervals: 95%, papers resampled.

| Link | Rules | Heron | Docling | Heron minus rules | Heron minus Docling |
|---|---|---|---|---|---|
| section_of | 0.677 | 0.844 | 0.835 | +0.116 to +0.225 | -0.003 to +0.020 |
| caption_of | 0.796 | 0.879 | 0.888 | +0.028 to +0.148 | -0.039 to +0.019 |
| refers_to | 0.910 | 0.932 | 0.948 with our rule, none itself | | -0.037 to +0.003 |

Heron is level with Docling, and the rules are behind both on sections and captions. There is no claim of better links.

**Time.** 16 of the papers, one worker, 4-core Xeon at 2.2 GHz without GPU, start of the program included:

| Tool | Seconds | Same bytes in a second run |
|---|---|---|
| Rules | 128 | 16 of 16 |
| Heron | 564 | 16 of 16 |
| Docling without OCR | 784 | 10 of 16; text and types the same in all, boxes differ by under 0.0001 points |
| Docling, default | 1,545 | not run twice |

On these 16 papers Docling without OCR scores 0.758 and 0.967, Heron 0.751 and 0.907 (sections, captions).

**Tried in the same round and not merged.** Short running lines and margin text in every chunk: on 1,000 web PDFs the share of pdfium's words rose from 0.975 to 0.976, but page Recall@5
fell on FinanceBench (0.484 to 0.474, two questions), MMLongBench (-0.003) and TAT-DQA (-0.002), with OHR-Bench and UDA level. No interval was clearly below zero.
Following links from the top five chunks finds no more missed evidence than taking as many neighbouring chunks (OHR-Bench, tuning half: 53 against 58 of 118).

**Kept.** The scorer, and the corrected numbers in the README.

## Stage 66 -- Captions inside figures and tables (2026-12-27)

**Why.** On 69 tuning papers with the layout model 116 captions had no right link. 58 are supplementary figures that the PDF does not have. Of the rest, 19 were part of a table or figure block
and 6 had their number on a line of its own.

**What.** A drawing ends where a numbered figure caption starts in its lower half. A one-line "Table 2 Title." above a borderless table is not its first row.
"Figure 3" alone on a line takes the line below it. "Figure 3 shows" and "Table 2 lists" do not open a caption.

**Result.** 64 held-out PMC papers, F1. Intervals: 95%, papers resampled. Before is the state after Stage 64.

| Link | Rules before | Rules after | Heron before | Heron after |
|---|---|---|---|---|
| caption_of | 0.796 | 0.876 (+0.038 to +0.135) | 0.879 | 0.893 (+0.004 to +0.028) |
| refers_to | 0.910 | 0.938 (+0.010 to +0.052) | 0.932 | 0.938 (+0.000 to +0.018) |
| section_of | 0.677 | 0.678 | 0.844 | 0.845 |

Against Docling (0.888 for captions) the rules are now level, -0.067 to +0.042. They stay behind on sections (0.678 against 0.835).

**Search.** Chunks differ in 18 of 648 documents: none of OHR-Bench, FinanceBench and TAT-DQA, 16 of UDA, 2 of MMLongBench. Recall@5 on UDA goes from 0.847 to 0.844 by text
(-0.007 to 0.000) and from 0.850 to 0.849 by page; the other sets do not move.

**Kept.** No word of the 69 tuning papers was lost or doubled. Left: headings inside other blocks, two captions with one target, captions missing from the blocks.

## Stage 67 -- The reranker of rag() dropped most of the text; embeddings measured (2026-12-27)

**Why.** `rag(rerank=True)` returned only the 20 chunks that the reranker had read, about 2,000 of the 6,000 words it may return. So it found less evidence than without the option.

**What.** The reranker reads 100 chunks (`RERANK_CANDIDATES`), and the matches it did not read follow after them.

**Result.** Evidence found within 6,000 words, span rule, 50/150 chunks, held-out half of each set. Intervals: 95%, documents resampled, against the default.

| | FinanceBench, 79 questions | UDA, 390 questions |
|---|---|---|
| Default, words only | 0.534 | 0.923 |
| `rerank=True` before | 0.388 (-0.228 to -0.077) | 0.871 (-0.075 to -0.032) |
| `rerank=True` now | 0.603 (-0.007 to +0.143) | 0.924 (-0.007 to +0.008) |
| Words and embeddings together | 0.670 (+0.067 to +0.212) | 0.983 (+0.041 to +0.081) |

Embeddings are MiniLM-L6 with rank fusion, measured only, not in `rag()`. On TAT-DQA they give 0.980 against 0.978 and on OHR-Bench 0.845 against 0.848. The rule set before the run asked
for +0.02 on both financial sets, so the default stays.

**Kept.** The repair of the reranker.

## Stage 68 -- Larger headings in their own typeface (2026-12-27)

**Why.** With rules only, 0.685 of the section links of 69 tuning papers were right (F1), with the layout model 0.854. Of 632 links that only the model got, 553 were headings the rules
missed. 499 of these were set larger than the text and 294 ran over more than one line; the counts overlap.

**What.** One rule: lines that are larger than the text, share one typeface and size, and stand above smaller text in another typeface are one heading. It uses the limits that were already there.

**Result.** F1 of `section_of`. Intervals: 95%, papers resampled.

| Papers | Rules before | Rules after | Heron before | Heron after |
|---|---|---|---|---|
| 69 tuning papers | 0.685 | 0.789 | | |
| 64 held-out papers | 0.678 | 0.778 (+0.064 to +0.142) | 0.845 | 0.847 |

Captions and mentions stay level. Docling has 0.835, so the rules are still behind it (-0.082 to -0.031).

| Other checks | Before | After |
|---|---|---|
| 900 labelled layout pages, headings | 0.712 | 0.722 (+0.003 to +0.017) |
| The same pages, headers and footers | 0.700 | 0.699 (-0.003 to 0.000) |

Forms and table pages do not change.

**Search.** Chunks differ in 155 of 648 documents. Recall@5, change by text and by page: OHR-Bench +0.001 and 0.000, FinanceBench 0.000 and 0.000, UDA -0.001 and +0.001,
TAT-DQA -0.001 and +0.001, MMLongBench 0.000 by page (-0.0003). No interval is clear of zero on the lower side.

**Kept.** Two tuning papers lost seven right links together. Left: headings that run into the paragraph, and headings smaller than or as large as the text.

## Stage 69 -- Fresh papers: a gain on sections that did not carry over (2026-12-27)

**Why.** The 64 held-out papers had been scored after several changes, and they come from the same seven journals as the tuning papers.

**What.** 60 papers from 2022 that no change had seen: 28 from those seven journals, 32 from seven others (Nucleic Acids Research, Sensors, JMIR Medical Informatics, BMJ Open, Heliyon,
Royal Society Open Science, ACS Omega). JAMA Network Open refused the downloads. "Before" is commit 7c921bf, "after" has Stages 63 to 68. Docling ran without OCR, with our mention rule on its output.

| F1 | Rules before | Rules after | Heron before | Heron after | Docling |
|---|---|---|---|---|---|
| Sections | 0.680 | 0.729 (+0.018 to +0.086) | 0.806 | 0.806 | 0.840 |
| Captions | 0.812 | 0.830 (+0.003 to +0.037) | 0.853 | 0.855 | 0.906 |
| Mentions | 0.733 | 0.873 (+0.075 to +0.218) | 0.748 | 0.883 (+0.072 to +0.211) | 0.950 |
| Average | 0.742 | 0.811 | 0.803 | 0.848 | 0.899 |
| Average, known journals | 0.769 | 0.875 | 0.838 | 0.893 | 0.915 |
| Average, other journals | 0.721 | 0.761 | 0.776 | 0.815 | 0.887 |

- The heading rule of Stage 68 lifts sections from 0.671 to 0.784 on the known journals and not at all on the others (0.687 before and after). Held-out papers of the same journals did not show this.
- The caption rule of Stage 66 helps the known journals (0.857 to 0.888) and hardly the others (0.775 to 0.780). The mention rule of Stage 64 helps both.
- Docling is ahead of Heron by 0.049 (0.021 to 0.085). "Level with Docling", as the README said after Stage 65, was true only of the 64 papers. The README now shows these 60.
- Sensors is the worst journal: captions 0.42 against 0.89 for Docling, mentions 0.57 against 0.95 (five papers).

**Robustness.** 1,000 more PDFs from the web, before and after: no crash, timeout or lack of memory. Words found 0.964 to 0.968, in seven right-to-left files 0.238 to 0.771. The 58 files with
unreadable glyph codes did not improve, and one file fell from 0.909 to 0.885.

**Rule from now on.** Hold out whole journals, not only papers.

## Stage 70 -- `rag(embeddings=True)` (2026-12-27)

**Why.** Words and embeddings together found clearly more evidence on FinanceBench and UDA (table in Stage 67).

**What.** An option, off by default: the best 200 chunks by meaning (MiniLM-L6) and the best 200 by words, joined by reciprocal rank fusion. All other chunks follow, so a large word budget loses nothing.
Parsing does not change and uses no model.

**Check.** On two 10-K reports the first 200 chunks are the same as in the measured setup for 10 of 10 questions. On a laptop CPU the first question took 9.5 and 10.6 s, because the chunks
are encoded then, and later ones about 0.02 s; word search takes under 0.001 s.

**Kept.** As an option, because TAT-DQA (0.978 to 0.980) and OHR-Bench (0.848 to 0.845) hardly move and the extra install is large.

## Stage 71 -- Headings and captions on more journals: tried, not merged (2026-12-27)

**Why.** Rules reach an average of 0.761 on journals they were not tuned on, against 0.887 for Docling (Stage 69).

**What.** 50 tuning papers from ten other journals. Four rules lifted their average F1 from 0.754 to 0.803. Each was then checked on data it had not seen.

| Rule | Gain on the tuning papers | Why it is out |
|---|---|---|
| Text that repeats on three pages is a page header at any size | part of the 0.803 | removes real headings that repeat; the test suite found it |
| Headings of several lines in capitals | 0.002 | too small to keep |
| Numbered headings in normal text ("3.2.1. Data") | part of the 0.035 left | headings on 900 labelled pages 0.704 to 0.700 and on 900 others 0.712 to 0.708, no interval includes zero; the loss sits on government tenders in the set looked at, which number their clauses |
| One figure or table for each numbered caption | captions 0.721 to 0.787 | search on FinanceBench: MRR by span 0.2305 to 0.2243 (-0.0131 to -0.0009), Recall@5 0.388 to 0.370 (-0.044 to +0.002) |

The caption rule changed nothing on the labelled pages and hardly anything on the other four search sets. The rule set before the run looked at Recall@5 only and would have let it pass. It is out
because the loss in MRR is clear and financial search is a goal.

**Before values** on 40 papers from eight journals that are in no other set, average F1: rules 0.781, Heron 0.810, Docling 0.860 with our mention rule.

**Left to try.** The caption rule without the change in which chunk a caption goes to.

## Stage 72 -- The published packages on three systems (2026-12-28)

**Why.** "Same PDF in, same chunks out" was measured on one machine (95 of 95 documents). Users install from PyPI or npm on other systems.

**What.** The workflow `published.yml` installs a released version by name and parses ten public PDFs: four papers, a tax form, a law, an RFC, a Federal Reserve statement and two Arabic documents.
Six runs come from PyPI (Ubuntu, Windows, macOS with Python 3.11 and 3.13), three from npm (Python 3.12, 3.14 and 3.15, chosen by uv) and one has the network switched off.

**Result.** Version 0.9.0, run 52140672408: text, sections, pages and boxes are identical in all ten runs for all ten PDFs, with numpy 2.4.6 and 2.5.5. Rules only; OCR and the layout model are not in this test.

**Kept.** To be run by hand after each release.

## Stage 73 -- Section names from the PDF outline (2026-12-28)

**Why.** On textbooks the section names were mostly wrong. A list item, caption or contents line with a number ("6 Parallel Processors from Client to Cloud 500") became the top heading and stayed for hundreds of pages. On eleven books the right deepest section was named in 0.447 of the chunks.

**What.** `chunking/outline.py` reads the bookmarks, finds each title on its target page and gives every chunk the path that holds at its middle word. An outline is ignored when fewer than half of its titles are printed on their pages. Only section names change: labels, chunk borders and text stay as they are.

**Result.** Unseen documents, rule written before the scores:

| | before | after |
|---|---|---|
| 64 papers, right deepest section, against publisher XML | 0.734 | 0.952 |
| 64 papers, a wrong section named | 0.063 | 0.032 |
| 4 textbooks, right deepest section, against their outlines | 0.461 | 0.990 |
| 7 further books, the same | 0.438 | 0.862 |

For the books the outline is both source and truth, so they only show that the names arrive. The papers are the independent proof.
Chunk text is identical in all 112 documents. 36 papers without an outline are identical in every output. Relations: section_of F1 0.717 to 0.719, captions and mentions unchanged.
A first version failed the rule (wrong section 0.077): several headings inside one text block all took the start of the block. Headings are now placed by their offset in the text. The cause was found on these same papers, so for the second version they are not fully unseen.

A review then found slow cases with hostile outlines, matches inside longer words, rotated pages and missing names outside a partial outline; all fixed, and the numbers above are from after that. 10,000 equal titles on one page take 0.2 s.

**Not solved.** PDFs without an outline (36 of 100 papers, 70 of 84 financial reports) are as before. One of the seven books draws its chapter titles as pictures, so its outline is rejected (0.05).

**Kept.** `OUTLINE_SECTIONS = True`.

## Stage 74 -- The paper corrected and split from the tool (2026-12-29)

**Decision (user).** The paper and the SFI tool are kept apart. The paper will use DocStruct 0.9.0, frozen; later tuning does not go into it.

**Corrected in `paper/main.tex`.** It called the 3,558 OHR-Bench questions human-written. GPT-4o wrote them and the benchmark's authors checked them (arXiv:2412.02592, section 3.2). It also described the vision detector as an optional part of DocStruct. That detector was removed, so it now appears only as a tested and rejected idea in the failure analysis. Figures 1 and 2 no longer show it.

**Measured.** Nothing new. No score in the paper changes; its tables still predate 0.7.0 and will be replaced when 0.9.0 is run.

## Stage 75 -- Term sheets, tables over page breaks, figures of papers (2026-12-29)

**Why.** A run on 31 private finance documents showed two gaps: lists of labels and values came out as loose lines, and a ruled table that goes on after a page break was cut in two. On 90 open access papers of the Prajnya benchmark (round 5) the rules found 0.678 of the figures, Docling 0.959.

**What.**
- `geometry/labels.py`: a list of labels with their values beside them becomes a table of two columns.
- `geometry/table_breaks.py`: a ruled table goes on after a page break.
- Text and drawings hidden by a clipping path are left out. Running headers beside long tables are found. A caption leaves the table block it was swallowed by.
- Figures: page decoration no longer glues marks together, panels are grouped, and a numbered caption without a figure above it is looked for again (a frame drawn around the figure, or panels that stand far apart). A caption right under the labels of a plot is split off when it is set in small print of another size.

**Review.** An independent review found seven faults. Tables under drawn marks lost words. Framed forms, framed notes and a table with its title underneath became figures. Notes became captions. Supplement captions were rejected. The search for frames had no limit. All seven were fixed, each with a test.

Two fixes were too strict. They cost 15 figures across the three paper sets, from 649 to 634 of 709. After correction the rules found 649 again.

**Result.** Main against the final branch. On papers we counted figures and tables linked to the right caption.

| | n | before | after |
|---|---|---|---|
| Private term sheets, label with its value | 142 | 72 | 124 |
| Private documents, tables over a page break | 16 | 0 | 15 |
| 50 tuning papers, figures | 297 | 221 | 280 |
| 50 tuning papers, tables | 142 | 98 | 130 |
| 45 Prajnya papers used for tuning, figures | 261 | 185 | 234 |
| 45 Prajnya papers used for tuning, tables | 38 | 30 | 31 |
| 40 papers not used for tuning, figures | 151 | 123 | 135 |
| 40 papers not used for tuning, tables | 59 | 38 | 55 |

The review fixes left the output on the private documents unchanged. The best other tool on the term sheets was pymupdf4llm with 110. We looked at the term sheets and the 16 page breaks while writing the rules.

The 40 papers were scored five times, by totals only. The same three items that main links were lost on the 50 tuning papers (jcm PMC9820897 figure 1, materials PMC9822150 table 5, materials PMC9822483 figure 5).

**Unread papers.** We split the 90 Prajnya papers by field and journal before reading any score by paper. We had seen the journal averages. We scored the 45 unread papers once, by totals only (run 52417445371). Figures went from 211 to 254 of 283 and tables from 27 to 32 of 36. False figures stayed at 0 and false tables fell from 3 to 2. We lost two items that main links and did not look at them.

**Full Prajnya scorer.** All 90 papers, run 52418009915. We used half for tuning, so this is no unseen test.

| | before | after | Docling rerun | Prajnya round 5 |
|---|---|---|---|---|
| Figures found | 0.678 | 0.832 | 0.959 | 0.965 |
| Tables found | 0.766 | 0.816 | 0.704 | 0.918 |
| Body, figures and tables | 0.754 | 0.805 | 0.840 | 0.914 |
| Four groups, including formulas | 0.565 | 0.604 | 0.630 | 0.857 |

We find fewer figures than Docling and more tables. We trail Prajnya on all four measures. Against Docling the paired differences were -0.035 [-0.080, +0.012] for body, figures and tables and -0.026 [-0.060, +0.009] for four groups. Both 95% intervals include zero.

Labelled layout pages (240): table 0.668 to 0.712 [+0.007, +0.091], caption 0.686 to 0.734 [0, +0.122], figure 0.129 to 0.159 [0, +0.084], text and headings unchanged, 0.015 s more for each page.

**Search.** Main against the branch, run 52418009890. On the 212 MMLongBench-Doc questions about text or tables, page recall within 2,000 words fell from 0.673 to 0.662. The 95% interval now includes zero both by question [-0.0252, +0.0008] and by document [-0.0251, +0.0008].

Only these changes had a 95% interval that excluded zero in either column.

| Set and measure | main | branch | by question | by document |
|---|---|---|---|---|
| OHR-Bench finance, span MRR | 0.5076 | 0.5200 | [+0.0047, +0.0206] | [+0.0024, +0.0240] |
| OHR-Bench finance, span recall within 1,000 words | 0.5494 | 0.5590 | [+0.0011, +0.0188] | [+0.0019, +0.0194] |
| OHR-Bench finance, page MRR | 0.6761 | 0.6709 | [-0.0172, +0.0063] | [-0.0114, -0.0009] |
| OHR-Bench law, page Recall@5 and All-evidence@5 | 0.9320 | 0.9347 | [+0.0007, +0.0053] | [0.0000, +0.0072] |
| UDA papers, evidence on 2+ pages, span recall within 2,000 words | 0.8403 | 0.8501 | [+0.0010, +0.0208] | [+0.0007, +0.0209] |

Total parse time was 1.070 times main's. The median ratio per document was 1.056 on OHR-Bench, 1.049 on FinanceBench, 1.163 on UDA and 1.050 on MMLongBench-Doc.

**Not solved.** A caption on the page after its figure. Tables without any lines. A logo repeated on each page counts as a figure. An even-odd clipping path with a hole still gives doubled text, as before. On papers we still find fewer tables than Prajnya.

**Kept.** All changes, including the review fixes. The main reason was the gain in both figures and tables on the unseen papers.

## Stage 76 -- Chunker rankings with the benchmark's markup removed (2026-12-29)

**Why.** 92% of OHR-Bench's table evidence strings hold LaTeX or table markup that PDF text never contains, so `span` and `region` marked correct chunks as misses. The paper asks whether chunker scores can be trusted, so this came first.

**What.** `eval/markup.py` strips markup. The rules were fixed before any real chunker was scored. `scripts/rescore_markup.py` retrieves once per tool and scores the same chunks four ways: as written, evidence cleaned, both cleaned (the main result) and a looser word match (`words`, chosen after seeing trial cases, so only a sensitivity check). Eight chunkers, 95 documents, 3,558 questions, no failures, DocStruct 0.9.0, LumberChunker from its saved answers. Actions run 52399936898.

**Result.** Full tables in `reports/markup/summary.md`.

| | as written | both cleaned |
|---|---|---|
| tables: any two rules disagree | 60.2% | 31.0% |
| tables: only the page rule says found | 39.4% | 19.2% |
| text: any two rules disagree | 11.8% | 11.2% |
| all, span: DocStruct | 0.714 (1st) | 0.791 (2nd) |
| all, span: PyMuPDF4LLM, one chunk per page | 0.699 (3rd) | 0.814 (1st) |
| tables, span: PyMuPDF4LLM | 0.188 (7th) | 0.602 (2nd) |

On tables, 5 of 28 pairs swap under each text rule, and all 10 swaps involve PyMuPDF4LLM: it writes markup into its own chunks. The other seven keep their order. After cleaning, the page ranking and the text rankings on tables are unrelated (Kendall tau -0.14 for span, 0.00 for region).

**100 table questions read one by one.** Labels by Claude, blind to rule and tool, one reader. All rules found: the answer was there in 20 of 20. No rule: 2 of 20. Only the page rule: 21 of 60 (35%, interval 24 to 48%). So most of the leftover disagreements are real misses, the right page but the wrong part of it, and about a third are text rules missing an answer that is there.

**We lose.** DocStruct's first place under `span` was an artefact of the markup. README says so now.

**Not settled.** The winner under cleaned `span` returns whole pages (425 words a chunk against our 272), and scores are over five chunks, not equal words. The 2,000-word comparison has to be redone on cleaned text. One benchmark only. The labels need a human check before they are quoted in the paper.

**Kept.** The cleaning, as an evaluation option. The leaderboard's default scoring is unchanged. The paper's stop rule (rankings barely move and leftovers are mostly benchmark errors) is not met.

## Stage 77 -- The cleaned comparison at equal text length (2026-12-29)

**Why.** In Stage 76 the winner under cleaned `span` returned whole pages, and scores were over five chunks whatever their length.

**What.** `scripts/markup_budget.py` reads each tool's ranked chunks until 500, 1,000 or 2,000 words are used, counted after markup is stripped. The chunk that crosses the limit counts for the share that fits. Same 95 documents and 3,558 questions, Actions run 52416951243. The report job writes its tables as notices.

**Result.** Evidence found in 2,000 words, markup removed (place). All budgets in `reports/markup/equal_length.md`.

| | page | span | region |
|---|---|---|---|
| LumberChunker | 0.960 (4) | 0.934 (1) | 0.903 (1) |
| DocStruct | 0.904 (6) | 0.909 (2) | 0.855 (2) |
| LangChain | 0.973 (2) | 0.899 (3) | 0.812 (5) |
| Unstructured | 0.982 (1) | 0.898 (4) | 0.835 (3) |
| PyMuPDF4LLM, one chunk per page | 0.806 (7) | 0.896 (5) | 0.827 (4) |

- PyMuPDF4LLM's first place under `span` was length: it is 5th here, and 7th at 500 words.
- DocStruct's second place is level with LangChain and Unstructured (each 95% interval by document includes zero) and clearly behind LumberChunker (-0.025 span, -0.048 region).
- **We lose at short lengths.** With 500 words DocStruct is 6th under `span` and 5th under `region`, behind Docling, LangChain, Unstructured and LumberChunker.
- The rules still disagree on tables: 64.2% as written, 30.9% cleaned (text 11.8% and 11.1%). On tables the page ranking hardly relates to the text rankings (Kendall tau 0.21 [-0.07, 0.36] for span, 0.07 [-0.14, 0.29] for region).

**Not settled.** For 4 to 9% of questions a tool's retrieved pool held fewer than 2,000 words, most often Unstructured and LangChain, which can cost them a little. Which rule is right still needs real answers.

**Kept.** The report, and equal length as the main comparison for the paper.

## Stage 78 -- Small answer test: does "found" mean the question can be answered? (2026-12-29)

**Why.** Stages 76 and 77 show that the page, span and region rules disagree, not which one is right.

**What.** `scripts/answer_test.py`, rules and main measure fixed before any answer. 500 cases of the eight chunkers, 50 for each of five outcomes on tables and on text, weighted back to all 28,104 cases. The model reads the first 2,000 words retrieved. 200 controls. DeepSeek-V4.1-Flash-1214 on DeepInfra, thinking off, 925 calls, $0.195 at list price. Actions run 52532411823. Approved by the user.

**Result.** `reports/answers/small_test.md`.

| the rule agrees with a correct answer | page | span | region |
|---|---|---|---|
| tables | 76% [70, 83] | 78% [72, 84] | 76% [69, 82] |
| text | 89% [81, 94] | 89% [82, 94] | 89% [82, 94] |

- **No rule is better than another.** Span minus page on tables is +2.0 points [-4.2, +6.9].
- **All three are weaker on tables:** wrong for about one case in four, against one in nine on text.
- When only the page rule says found, 42% of table answers were right; when only a text rule does, 40%. When all agree, 86%. When none does, 2%.
- **The marked table evidence is often not enough.** Given only that evidence, the model answered 38% of table questions, against 94% on text. It is often one row without column headings. Without any text it answered 8% and 16%.

**Not settled.** One model, one benchmark, 50 cases per cell, 35 documents for tables. The test looks at single cases; whether a rule ranks the chunkers as their answers do needs the full run. The grades still need a person's check.

**Kept.** The script and workflow, left in plan mode, which spends nothing.

## Stage 79 -- OHR-Bench table evidence repaired (2026-12-29)

**Why.** In Stage 78 the marked table evidence alone answered 38% of table questions. 90% of it is one row without column headings.

**What.** `docstruct/eval/table_evidence.py` finds the row in the benchmark's own page text and adds the caption, heading rows, group label and the footnotes it points to. It never sees the question, the answer, a chunker's output or a score. The rules were adjusted on match counts and 18 samples, then frozen before any answer (6b3eccb). `scripts/repair_table_evidence.py` asks DeepSeek with both versions: 2,477 calls, $0.056, Actions run 52536865629, approved by the user. `scripts/rescore_repaired.py` then scores the eight chunkers again, free, run 52537071798.

**Result.** 640 of 847 repaired, 123 are prose and need no headings, 84 were not found on the page and stay as they were. `reports/repair/deepseek.md`:

| correct answers from the evidence alone | as marked | repaired | whole page (200 asked) |
|---|---|---|---|
| all 847 table questions | 43.4% | 76.7% (+33.3 [26.9, 38.9]) | 87.0% |
| the 640 repaired | 37.0% | 81.2% (+44.2 [37.4, 50.3]) | 87.2% |

- On the 149 repaired cases also asked with the whole page, the repair scores 84.6% and the page 87.2%, with a median of 58 words against 543.
- **It does not make the scoring rules better** (`reports/repair/rescore.md`). Agreement with a correct answer goes from 78.1% to 74.0% for `span` (-4.1 [-9.3, +1.4]) and from 76.1% to 74.7% for `region`. The rules disagree on 36.2% of table cases, against 31.8%.
- It does move the table ranking under `span`: LangChain falls from 2nd to 4th, DocStruct goes from 3rd to 2nd, PyMuPDF4LLM from 4th to 3rd. This helps us, and nothing yet shows that the new order is the right one.

**Not settled.** One model answered and graded. A person still has to check 100 repaired cases; below 90 sufficient, tables are dropped. Which ranking is right needs answers for every chunker.

**Kept.** Evidence repair as a separate option; the default gold does not change.

## Stage 80 -- Are 100 repaired evidences enough? Labelled by models, not people (2026-12-29)

**Why.** Stage 79 set a gate: at least 90 of 100 repaired cases must be sufficient, or tables are dropped. The user asked for two models and Claude as the judge instead of a person.

**What.** Sonnet and Codex (gpt-6-luna, high effort) labelled the same file separately. Claude settled the 7 disagreements and read the other 93 too. Labels in `reports/repair/sufficiency_100_*.csv`.

**Result.** Sonnet 83 yes, Codex 90 yes, same label in 93 of 100 (kappa 0.70, unsure counted as no). **Final 87 of 100, so the gate is missed.** Of the 7 disagreements, 3 became yes and 4 no. No yes that both gave was overturned. One shared no became yes, because the checking page had dropped a symbol that is in the evidence; that page fault also explains one of the 3.

- 4 of the 13 failures are faults of the repair: it dropped a marked line it could not match (29, 59) or missed a model name on a row above (16, 57).
- 6 are the benchmark's: the question compares or lists things and only part of what it needs is marked (10, 14, 33, 42, 70, 89). The other 3 are 54, 61 and 77.

**Not settled.** These are model labels and the paper can not call them a human check. With 100 cases, 87 and 90 are not clearly different. Fixing the repair now would tune it on this sample, so a fixed repair needs 100 new cases.

**Kept.** The labels. The repair is unchanged.

## Stage 81 -- Second round: the fixed repair on 100 new cases (2026-12-29)

**Why.** 4 of the 13 failures in Stage 80 were faults of the repair.

**What.** Three fixes: a name that spans rows is added, marked lines that match no row are kept, and lost backslashes are restored. 647 of 847 are now repaired. 100 new cases, none from round 1, same instructions and models. Claude settled 14 disagreements (8 yes, 6 no) and read the rest.

**Result.** Sonnet 69 yes, Codex 81 yes, same label in 86 (kappa 0.63). **Final 76 of 100. The gate of 90 is missed again.** No yes that both gave was overturned. Round 1 was 87, and both numbers have to be reported. Labels in `reports/repair/sufficiency_round2_*.csv`.

| why the 24 failed | cases |
|---|---|
| the question needs other rows ("which is highest") and one is marked | 10 |
| the evidence contradicts the question or the reference answer | 5 |
| headings or values are garbled in the benchmark's page text | 4 |
| faults of the repair | 5 |

- **A better repair would not be enough:** without its 5 faults this round would reach 81.
- The two rounds are not the same kind of sample. Both go document by document, so round 2 has fewer short documents, whose table questions round 1 had partly used up.

**Not settled.** Model labels, not a human check. The answers with DeepSeek (Stage 79) used the first version of the repair.

**Kept.** The fixed repair and both rounds of labels. No third round.

## Stage 82 -- Would a text-only ranking run settle anything? (2026-12-29)

**Why.** The user dropped tables from the chunker ranking and asked for a plan and price for text questions.

**What.** `scripts/plan_text_run.py` simulates the run from the saved chunks and the shares of correct answers in Stage 78, drawing the documents again each time. Free, `reports/answers/plan_text_run.md`.

**Result.** At 500 words the page and text rules give nearly the same order on text (Kendall tau 0.93 for `span`, 0.79 for `region`), so there is little to test. At 2,000 words they differ, but:

| 2,000 words, 8 chunkers | cost | `span` closer to the answers than `page` | `region` closer than `page` |
|---|---|---|---|
| 1,000 questions | about $3 | +0.08 [-0.32, +0.43] | +0.19 [-0.18, +0.54] |
| all 2,666 | about $8 | +0.14 [-0.14, +0.43] | +0.22 [-0.07, +0.50] |

- **Even the full run would most likely end without an answer:** every interval includes zero. Eight chunkers are too few to rank three rules.

**Not settled.** The simulation assumes the small test's shares, measured on 50 cases per outcome.

**Kept.** The script. The run is not recommended.

## Stage 83 -- Do the OHR-Bench faults appear in FinanceBench too? (2026-12-31)

**Why.** The user made the paper about faults in the benchmark and asked for a second benchmark first, free.

**What.** Seven chunkers (no LumberChunker, its saved answers cover OHR-Bench only) on all 84 FinanceBench reports, 189 evidences, no failed document (Actions run 52546240107). `scripts/compare_benchmarks.py` then changes one scoring choice at a time on both benchmarks (run 52998630831). A reversal is clear when one chunker is ahead under one setting and behind under the other, both with 95% intervals that exclude zero. Two models labelled 100 evidences of each benchmark and Claude settled the 22 disagreements. The four checks were fixed before any result. This one-choice-at-a-time comparison was written after seeing the first FinanceBench tables.

**Result.** `reports/second/`. Kendall tau between the two orders, and clear reversals out of 21 pairs, markup removed unless it is the choice:

| choice changed | OHR-Bench | FinanceBench |
|---|---|---|
| top 5 chunks to first 500 words, `span` | -0.52, 12 | -0.05, 3 |
| top 5 chunks to first 500 words, `page` | 0.71, 0 | -0.43, 7 |
| top 5 chunks to first 2,000 words, `span` | 0.05, 4 | 0.43, 1 |
| `page` to `span`, at 2,000 words | 0.24, 5 | 0.14, 5 |
| `page` to `region`, at 2,000 words | 0.33, 4 | 0.62, 2 |
| `span` to `region`, at 2,000 words | 0.71, 0 | 0.33, 4 |
| markup left in to removed, `span`, 2,000 words | 0.43, 1 | 0.71, 0 |
| MRR to found in the top 5, `span` | 0.90, 0 | 1.00, 0 |

| evidence is enough to answer (model labels) | OHR-Bench | FinanceBench |
|---|---|---|
| all | 77 of 100 | 95 of 100 |
| of them tables / text in OHR-Bench | 28 of 50 / 49 of 50 | not split |

- **Text length carries over.** Five chunks are 570 to 3,910 words on OHR-Bench and 505 to 5,279 on FinanceBench. LlamaIndex's semantic chunker is first on FinanceBench by top 5 under every rule and last at 500 words.
- **The rule carries over.** At equal length `page` and `span` order the chunkers differently on both, with 5 clear reversals each, but not the same 5. The page rule tends to put the tools with small chunks first.
- **Markup mostly does not.** FinanceBench evidence has no LaTeX. Only PyMuPDF4LLM moves, because of the markup in its own output.
- **Missing headings do not.** They are a fault of OHR-Bench's tables.
- **The rules disagree more on tables only in OHR-Bench:** 31.0% on tables against 11.2% on text, but 15.5% against 21.8% on FinanceBench.
- **DocStruct loses to LangChain on FinanceBench:** at 2,000 words by `region` 0.376 against 0.497 (-0.121 [-0.185, -0.059]); by `span` 0.409 against 0.460 is not a clear difference. At 500 words it is 5th under every rule.

**For the paper's ranking**, which leaves OHR-Bench's table questions out, the OHR-Bench column on its 2,666 text questions is weaker: `page` to `span` 0.52 with 2 clear reversals, `page` to `region` 0.43 with 3, top 5 to 500 words by `span` -0.10 with 9, markup 1.00 with none.

**Not new.** That chunkers must be compared at equal length is published: HiChunk (2509.11552), 2601.14123 and 2612.27580 all fix a token budget, and a blog post (cloudandsre.com, October 2026) shows the order changing on SQuAD. What no paper found so far shows is the effect of the page, span and region rules on the same PDF chunks.

**Not settled.** FinanceBench is small and hard: with 189 evidences many differences are within chance, and its 55 text evidences alone show no clear reversal between rules. The labels are from models, not people. Nothing here says which rule is right; Stage 78 found none better.

**Kept.** The scripts, both workflows and the reports.
