<h1 align="center">DocStruct</h1>

<p align="center">
  <strong>Turns PDFs into searchable passages, each with its page and section.<br>Runs on your computer, gives the same result every time, and needs no LLM.</strong>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/CandyButcher27/DocStruct/main/docs/demo.gif" alt="DocStruct parsing a two-column PDF page: layout blocks, column-aware reading order, and the chunks they assemble into" width="620">
</p>

<p align="center">
  <sub>DocStruct finds blocks on a two-column page, orders them and groups them into passages.</sub>
</p>

<p align="center">
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-blue">
  <img alt="License MIT" src="https://img.shields.io/badge/license-MIT-green">
</p>

<p align="center">
  <a href="#try-it">Try it</a> ·
  <a href="#when-to-use-it-and-when-not">When to use it</a> ·
  <a href="#install">Install</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#results">Results</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="https://github.com/CandyButcher27/DocStruct/blob/main/docs/API.md">API</a> ·
  <a href="https://github.com/CandyButcher27/DocStruct/blob/main/paper/">Paper</a> ·
  <a href="https://github.com/CandyButcher27/DocStruct/blob/main/gpt.md">Project overview</a>
</p>

## Try it

```bash
pip install docstruct-rag        # the import name is docstruct
```

Search *Attention Is All You Need* locally. Only the PDF download needs a connection. No LLM or API key is required.

```python
import urllib.request

import docstruct

path, _ = urllib.request.urlretrieve("https://arxiv.org/pdf/1706.03762", "attention.pdf")
pdf = docstruct.rag(path)
for passage in pdf.search("What BLEU score does the model reach on English-to-German?", max_words=200):
    print(passage.citation)
    print(passage.text)
```

Output, shortened:

```text
attention.pdf, page 8, 6 Results 6.1 Machine Translation
6 Results
6.1 Machine Translation
On the WMT 2014 English-to-German translation task, the big transformer model (Transformer (big)
in Table 2) outperforms the best previously reported models (including ensembles) by more than 2.0
BLEU, establishing a new state-of-the-art BLEU score of 28.4. ...
```

`pdf.prompt(question)` builds a prompt from the passages, and `pdf.ask(question, llm=my_llm)` sends it to your function.

`docstruct.rag(path, embeddings=True)` also searches by meaning. It needs `docstruct-rag[retrieval]`
and a 90 MB model download. It found more evidence in financial reports.

For Node.js, run `npm install docstruct-rag` (requires `uv`).

## When to use it, and when not

**Use DocStruct when**

- Files must stay private. Digital PDFs need no model download or network access to parse.
- You need the same chunks each time. Version 0.9.0 gave identical text, sections, pages and boxes for [10 public PDFs](https://github.com/CandyButcher27/DocStruct/actions/workflows/published.yml) on Windows, macOS and Linux, with Python 3.11 to 3.15, from PyPI and from npm. [What can change it](https://github.com/CandyButcher27/DocStruct/blob/main/docs/API.md#determinism-precisely).
- Speed matters. On a 4-core CPU without OCR, 16 papers took 2.1 minutes with rules, 9.4 with Heron and 13.1 with Docling, one paper at a time.
- You want page and section citations with each passage or need an MIT licence. Section names come from the PDF's outline (bookmarks) if it has a usable one: right for 95% of the passages in 64 papers. Without an outline they are guessed from font size and numbering, which often fails on textbooks.

**Choose another tool for**

- Complex tables, manuals or links in papers. [Docling did better](#against-other-tools-by-kind-of-document). On paper links, [mean F1](#layout-and-link-scores) was 0.899 for Docling against 0.848 for DocStruct with Heron.
- Scans and tables. [Marker scored higher](#against-other-tools-by-kind-of-document).
- Handwriting or Urdu. DocStruct's OCR is unreliable on handwriting and does not work for Urdu.

| Compared with | DocStruct's difference |
|---|---|
| LangChain recursive splitter | respects structure; carries section-path metadata |
| Unstructured.io (hosted) / LlamaParse | fully local, free, deterministic, section-filtered retrieval |
| pymupdf4llm | ahead of its section chunker (`to_chunks()`) under span and region relevance, behind it under page; closer to publishers' section boundaries (below); MIT licence, theirs is AGPL or commercial |
| LumberChunker (LLM-guided) | level under span, ahead of us under region and page, but needs ~9,500 model calls on OHR-Bench and its chunks change between runs |

## Install

The base package uses `pdfplumber` and `numpy`. Install extras as needed.

```bash
pip install "docstruct-rag[ocr]"          # scanned pages: PaddleOCR models on the CPU
pip install "docstruct-rag[layout]"       # optional layout model on the CPU
pip install "docstruct-rag[retrieval]"    # docstruct index / query (ChromaDB)
pip install "docstruct-rag[viz]"          # docstruct visualize (PyMuPDF)
pip install "docstruct-rag[langchain]"    # doc.to_langchain()
pip install "docstruct-rag[llamaindex]"   # doc.to_llamaindex()
pip install "docstruct-rag[all]"          # everything incl. benchmark tooling
```

## Quickstart

Use the PDF from [Try it](#try-it) to read the document in order or export its chunks.

```python
doc = docstruct.parse(path)
print(doc.sections())
print(doc.text[:200])
print(doc.markdown[:200])
print(len(doc.chunks), len(doc.tables))
```

`doc.to_json("chunks.json")` saves the chunks. Pass `password="secret"` to open a locked PDF
or `cache_dir=".cache"` to reuse layout results by file hash.
Catch `DocStructError` or a specific error such as `InvalidPDFError` or `EncryptedPDFError`.

### Chunks as records

`pdf.chunks` contains dictionaries with text, type, section, page range, metadata and source regions.

```python
record = pdf.chunks[0]
print(record["id"], record["section"], record["page_start"], record["page_end"])
print(record["source_regions"][0])
```

### Scanned PDFs

With the OCR extra, use `docstruct.parse("scan.pdf", extraction_backend="paddleocr")`.
For Tesseract, pass `extraction_backend="tesseract", languages=["hi", "en"]` for Hindi and English.
You can also pass your own OCR function.

Only pages that need it are read: scans, pages whose text is unreadable, and large pictures.
Digital pages of the same file stay as they are. For Hindi, Marathi and Nepali use
Tesseract (Hindi: 82% of characters right, against 37% with PaddleOCR); Tamil and Telugu read
better with PaddleOCR (80% and 79%).

### Optional layout model

With the layout extra, use `docstruct.parse(path, layout="heron")`.
[Heron](https://huggingface.co/docling-project/docling-layout-heron-onnx) (Apache-2.0) marks headings, captions, and page headers and footers. Rules still determine words and reading order.
It needs a 171 MB download and about 2 seconds a page on a laptop CPU.
Heron improves section and caption links but can hurt search. See [layout and link scores](#layout-and-link-scores).

### Kinds of documents

| | What DocStruct does |
|---|---|
| Scans | levels crooked pages, finds ruled lines, pictures and checkboxes, keeps OCR confidence |
| Tables | joins a table that runs over pages, repeats its header in every part, keeps its caption and footnotes |
| Manuals | marks chunks with steps and warnings, keeps a warning with the step after it, links "see Table 3" to its chunk |
| Forms | reads fillable fields and checkboxes; lists "label: value" pairs in `doc.fields` |
| Charts | keeps axis numbers, legend and labels with the caption (the text, not the plotted values) |
| Magazines | columns, small print under pictures as captions, running headers and page numbers apart |
| Slides | one chunk per slide, with speaker notes stored as PDF notes |

**Full API reference, including retrieval and the CLI: [`docs/API.md`](https://github.com/CandyButcher27/DocStruct/blob/main/docs/API.md).**

```bash
docstruct run paper.pdf --format md --out paper.md     # or text / json
docstruct index a.pdf b.pdf --db .chroma
docstruct query "results" --db .chroma --h1 "4. Experiments" --hybrid
docstruct visualize paper.pdf --out annotated.pdf      # inspect detections
```

## Results

The embedder and both retrievers are **held constant across every tool** — only the
chunker varies — so the tables below measure chunking and nothing else.

### The headline, and the catch: the relevance rule decides the winner

OHR-Bench: 95 born-digital documents and **3,558 questions**, written by GPT-4o and checked by
the benchmark's authors, not by us. The three columns score **identical chunks**; only the rule
that decides "is this chunk relevant?" changes. MRR over the first five chunks, 0.7.0:

| Tool | `page` | `span` | `region` | ctx words |
|---|---|---|---|---|
| **docstruct** | 0.747 (6th) | **0.715 (1st)** | 0.664 (2nd) | 2176 |
| pymupdf4llm, one chunk per page | 0.671 (8th) | 0.699 (3rd) | 0.604 (4th) | 2432 |
| pymupdf4llm `to_chunks()` | 0.755 (5th) | 0.650 (7th) | 0.603 (7th) | 802 |
| docling | **0.798 (1st)** | 0.663 (4th) | 0.626 (3rd) | 628 |
| unstructured | 0.796 (2nd) | 0.657 (5th) | 0.603 (5th) | **556** |
| langchain | 0.756 (4th) | 0.641 (9th) | 0.603 (6th) | 638 |
| llamaindex | 0.729 (7th) | 0.648 (8th) | 0.589 (8th) | 1430 |
| llamaindex_semantic | 0.652 (9th) | 0.654 (6th) | 0.575 (9th) | 4698 |
| lumberchunker (LLM), not rerun | 0.785 (3rd) | 0.710 (2nd) | **0.699 (1st)** | 1057 |

As first scored, under `span` and `region` DocStruct is ahead of every chunker that calls no LLM (each 95%
interval by document excludes zero; the closest is pymupdf4llm's page chunks under `span`,
+0.016). Under `page` docling and unstructured are clearly ahead of us, and pymupdf4llm's
`to_chunks()` is level (+0.008 [−0.012, +0.028]).

**Correction, 29 December 2026: part of the `span` and `region` columns is a benchmark artefact.**
92% of OHR-Bench's table evidence is written with LaTeX or table markup that a PDF's text never
contains. With that markup removed from the evidence and the chunks, version 0.9.0 is **no longer
first under `span`**: pymupdf4llm's page chunks score 0.814, DocStruct 0.791 and LumberChunker
0.790. Under `region` LumberChunker stays first (0.739), with pymupdf4llm's page chunks (0.721)
and DocStruct (0.716) level behind it. `page` is unchanged and `to_chunks()` was not rerun
([all numbers](https://github.com/CandyButcher27/DocStruct/blob/main/reports/markup/summary.md)).
pymupdf4llm's lead comes from its long chunks. With 2,000 words for every tool and the markup
removed, LumberChunker is first under `span` (0.934) and `region` (0.903). DocStruct is second
(0.909 and 0.855), level with LangChain and unstructured. With 500 words DocStruct is only 6th and 5th
([equal length](https://github.com/CandyButcher27/DocStruct/blob/main/reports/markup/equal_length.md)).
The 2,000-word table below is from 0.7.0, before the markup was removed.

Up to 25 December 2026 this table had only pymupdf4llm's page chunks, which was unfair to it: it
also has a section-aware chunker, `to_chunks()`, with section paths and page numbers. That row
uses version 2.3 with its default settings; version 2.1, used for the page chunks, scores
within 0.003 of it.

**The `span` and `region` leads partly come from longer chunks.** Give every tool the same 2,000 words of retrieved
text and the picture is closer:

| Evidence found in 2,000 words | `page` | `span` | `region` |
|---|---|---|---|
| **docstruct** | 0.891 | 0.802 | **0.783** |
| pymupdf4llm, one chunk per page | 0.815 | 0.760 | 0.684 |
| pymupdf4llm `to_chunks()` | 0.950 | 0.773 | 0.734 |
| docling | 0.967 | 0.782 | 0.758 |
| unstructured | **0.980** | **0.806** | 0.780 |
| langchain | 0.969 | 0.773 | 0.758 |
| llamaindex | 0.938 | 0.763 | 0.722 |
| llamaindex_semantic | 0.683 | 0.668 | 0.578 |

Here we tie unstructured under `span` and `region`, and five chunkers beat us under `page`.
Against `to_chunks()` we lead by 0.029 [0.011, 0.047] under `span` and 0.049 [0.013, 0.085]
under `region`, and trail by 0.059 [0.044, 0.076] under `page`. At 1,000 words the `span` and
`region` leads over it are gone.
`docstruct.rag()` therefore uses smaller chunks than `parse()`. Intervals for every cell:
[`reports/leaderboard/0.7.0.json`](https://github.com/CandyButcher27/DocStruct/blob/main/reports/leaderboard/0.7.0.json).

### Do the answers get better?

Not measurably. An LLM answered the same questions from `docstruct.rag()` prompts and from plain
PyMuPDF text cut every 400 words, with the same search and the same number of words. Answers were
graded twice without showing which tool they came from.

| Questions | words | DocStruct | plain PyMuPDF |
|---|---|---|---|
| OHR-Bench + MMLongBench-Doc, 135 | 2,000 | 96, 103 | 96, 97 |
| FinanceBench, 116 | 2,000 | 64, 65 | 60, 60 |
| FinanceBench, 116 | 6,000 (the default) | 73, 74 | 76, 76 |

None of these differences is significant. More words do help, for both. What DocStruct adds is
around the answer: page and section citations, text in reading order, tables as grids, and
chunks you can filter by section, all on your machine.

### Reading order on multi-column pages

Share of the olmOCR-bench order tests passed: is this sentence before that one? "Unseen" pages
were not used to tune DocStruct.

| Tool | tuning pages (375 tests) | unseen pages (372 tests) |
|---|---|---|
| **docstruct 0.7.0** | **0.872** | **0.892** |
| pymupdf4llm | 0.832 | 0.860 |
| the PDF's own text order | 0.856 | 0.849 |
| unstructured | 0.763 | 0.815 |
| docling | 0.731 | 0.804 |

On unseen pages the lead over unstructured and docling is clear; the lead over pymupdf4llm
(+0.032) and the PDF's own order (+0.043) is within the margin of error (39 documents). A test
also fails when a tool changes or drops the sentence: only 7 of our 747 failed on order itself,
against 22 for pymupdf4llm.

### Against other tools, by kind of document

Pages that were never used to tune DocStruct, with the measures and the rules for a verdict fixed
before the run. DocStruct is version 0.8.0. Every tool ran with OCR on and its LLM
options off, MinerU and Marker on a GPU, the others on CPU. DocStruct used PaddleOCR; in the row
of languages, PaddleOCR for English, Tamil and Telugu and Tesseract for the rest. Higher is better. The word in brackets
says where DocStruct stands against that tool.

| Kind (deciding measure) | DocStruct | Docling | unstructured | PP-StructureV3 | pymupdf4llm | MinerU | Marker* |
|---|---|---|---|---|---|---|---|
| Scans (passages that can be read) | 0.711 | 0.741 (unclear) | 0.459 (ahead) | 0.663 (unclear) | 0.564 (ahead) | 0.684 (unclear) | 0.830 (**behind**) |
| Complex tables (TEDS) | 0.759 | 0.902 (**behind**) | 0.388 (ahead) | 0.689 (unclear) | 0.433 (ahead) | 0.681 (unclear) | 0.876 (**behind**) |
| Manuals (words of headings) | 0.742 | 0.890 (**behind**) | 0.790 (unclear) | 0.792 (unclear) | 0.862 (**behind**) | 0.848 (unclear) | 0.755 (unclear) |
| Forms (answer after its question) | 0.613 | 0.542 (ahead) | 0.460 (ahead) | 0.555 (unclear) | 0.456 (ahead) | 0.522 (ahead) | 0.611 (unclear) |
| Reports (words of captions) | 0.658 | 0.782 (unclear) | 0.679 (unclear) | 0.554 (unclear) | 0.609 (unclear) | 0.434 (ahead) | 0.252 (ahead) |
| Magazines (passages in order) | 0.779 | 0.863 (**behind**) | 0.844 (unclear) | 0.826 (unclear) | 0.551 (ahead) | 0.866 (unclear) | 0.834 (unclear) |
| Slides (words of titles) | 0.712 | 0.762 (unclear) | 0.574 (unclear) | 0.681 (unclear) | 0.460 (ahead) | 0.749 (unclear) | 0.792 (unclear) |
| Mixed pages (passages in order) | 0.842 | 0.882 (unclear) | 0.887 (unclear) | 0.741 (ahead) | 0.793 (unclear) | 0.685 (ahead) | 0.832 (unclear) |
| Indian languages (characters right) | 0.741 | 0.714 (unclear) | 0.729 (unclear) | 0.618 (ahead) | 0.655 (ahead) | - | - |

\* Marker reads text with a generative model, also with its LLM option off. No other tool here does.

- Ahead or behind: the whole 95% interval of the difference, corrected for the number of tools,
  lies beyond 0.02. Unclear: these pages cannot settle it (42 to 160 pages a kind, 600 text
  blocks for the languages).
- **Docling is the strongest rival**: ahead of DocStruct on tables, manuals and magazines, behind it on forms. On captions of
  reports its lead (0.124) just misses the rule for a verdict.
- **Marker is ahead on scans and tables**, and DocStruct on captions of reports. On real pages with tables Marker passes 0.517
  of the cell tests, DocStruct 0.655.
- With Marker the intervals are corrected for one more tool. Without it, MinerU was clearly ahead on manuals, at the
  same scores.
- 82 of the 102 pages of manuals come from documents of which other pages were used for tuning, so that row flatters DocStruct.
- **For Indian languages, EasyOCR gets more characters right** on the nine languages it could read
  (by 0.042, unclear), and DocStruct more whole words (by 0.107). The first run of this row gave
  DocStruct 0.688: it threw away words that Tesseract was unsure of. That was fixed after the comparison, on other
  images, and only this row was run again.
- **Headers and footers still leak into the text of magazines**: 0.702 of them are kept out, against 0.859 for Docling,
  0.916 for Marker, 0.925 for PP-StructureV3 and 0.964 for MinerU.
- On real pages with tables, DocStruct passes 0.655 of the cell tests, Docling 0.782, MinerU 0.749, PP-StructureV3 0.723.
- The language row has 15 languages, English and Nepali among them, and PP-StructureV3 reads 8 of them. Docling
  ran with Tesseract there.
- PP-StructureV3 did not finish 15 of the 87 mixed pages in 15 minutes each. Its row counts the pages
  it finished. It took about 30 to 215 seconds a page, DocStruct 0.1 to 5.
- Docling and unstructured use layout models trained on DocLayNet, the source of the manuals and
  reports, which can favour them there.

All measures, intervals and versions:
[`reports/compare_tools.md`](https://github.com/CandyButcher27/DocStruct/blob/main/reports/compare_tools.md).

### Kinds of documents, measured

Public labelled pages, first OCR version against now, on the same pages with the same OCR
answers. F1 unless stated; 95% bootstrap interval by page. Many thresholds were chosen while
looking at a few of these pages, so expect somewhat less on your own files.

| Pages | Measure | before | now | difference |
|---|---|---|---|---|
| 140 scans of 7 kinds (OmniDocBench, PaddleOCR) | words in the right order | 0.658 | 0.710 | +0.052 [+0.037, +0.069] |
| | words of headings | 0.390 | 0.539 | +0.149 [+0.068, +0.223] |
| | words of captions | 0.140 | 0.255 | +0.114 [+0.016, +0.225] |
| | cells of tables | 0.511 | 0.532 | +0.021 [-0.060, +0.093] |
| 240 digital pages (DocLayNet) | words of headings | 0.643 | 0.699 | +0.055 [+0.002, +0.112] |
| | words of captions | 0.436 | 0.686 | +0.250 [+0.109, +0.398] |
| | words of tables | 0.536 | 0.667 | +0.131 [+0.049, +0.221] |
| | words of figures | 0.009 | 0.129 | +0.120 [+0.039, +0.214] |
| | running headers and footers | 0 | 0.476 | +0.476 [+0.418, +0.537] |
| 160 table images (PubTabNet, FinTabNet) | neighbouring cells | 0.621 | 0.656 | +0.036 [+0.013, +0.063] |
| 80 scanned forms (FUNSD) | question and answer pairs found | 0 | 0.242 | +0.242 [+0.175, +0.317] |
| | words kept in chunks | 0.912 | 0.892 | **-0.020 [-0.027, -0.014]** |
| | answer right after its question | 0.474 | 0.460 | -0.013 [-0.033, +0.001] |

Weak spots: captions and headings on scans, words inside figures, and forms whose labels do not
end with a colon.

### Older controls

These were run on 0.5.0. The `page` rule ranks chunkers almost exactly by chunk size:
Spearman ρ = −0.95 (p<0.001, n=8) between mean chunk length and MRR, against +0.12 under `span` and
−0.24 under `region`. Larger chunks could still help under `span`, so we matched
budgets two ways. Raising the baselines' top-k until their context matches ours
(unstructured k=20, langchain k=17, llamaindex k=8) leaves us ahead by 0.043–0.060
MRR under `span` and 0.047–0.064 under `region`
([`reports/budget/summary.md`](https://github.com/CandyButcher27/DocStruct/blob/main/reports/budget/summary.md)). Enlarging their chunks
instead removes the `span` lead (every p>0.3) but not the `region` lead (+0.027 to
+0.052), which is why `region` is the rule we lead with.

The page column replaced an earlier one (0.600 / 0.470) that came from benchmark
checkpoints written before DocStruct chunks declared every page they span; see
`notes.md` Stage 31.

We could find no prior chunking evaluation that varies the rule, so we publish all
three. Read [`gpt.md` §4.2 and §6.1](https://github.com/CandyButcher27/DocStruct/blob/main/gpt.md) before quoting
any row.

The `region` threshold of 0.7 was fixed before any scoring. Swept from 0.1 to 1.0 on
an earlier run without Docling or LumberChunker, a DocStruct configuration is 1st among
the model-free tools at all ten thresholds
([`reports/ohr_region_threshold_sweep.json`](https://github.com/CandyButcher27/DocStruct/blob/main/reports/ohr_region_threshold_sweep.json)).

The 200/500-word chunk bounds, first chosen on a withdrawn corpus, were re-swept on
OHR-Bench and PMC: no setting beats them significantly on retrieval; smaller minimums
and an 800-word maximum do slightly better on section boundaries.

### Section boundaries, with no retriever involved

Do the chunk boundaries land where the *document's own* boundaries land? Scored
against section boundaries the publishers wrote in JATS XML for **134 PubMed Central
papers** — gold that predates this project and was written for an unrelated purpose.
Pk and WindowDiff are **error** rates; lower is better. Docling and LumberChunker were
scored later on the 122 papers with locatable gold (rows marked 122); docstruct scores
0.4240 / 0.3447 on those 122.

| Tool | WindowDiff | Pk | Chunks | Docs |
|---|---|---|---|---|
| **docstruct** | **0.4226** | **0.3418** | 26.8 | 134 |
| pymupdf4llm, one chunk per page | 0.4800 | 0.4490 | 17.7 | 134 |
| docstruct + vision (removed) | 0.4818 | 0.3531 | 37.5 | 134 |
| llamaindex_semantic | 0.5337 | 0.5128 | 29.1 | 134 |
| lumberchunker | 0.6486 | 0.4793 | 60.6 | 122 |
| llamaindex | 0.6952 | 0.5979 | 42.7 | 134 |
| pymupdf4llm `to_chunks()` | 0.7671 | 0.5478 | 76.0 | 122 |
| docling | 0.8706 | 0.5926 | 106.5 | 122 |
| langchain | 0.8787 | 0.6200 | 85.6 | 134 |
| unstructured | 0.8933 | 0.6025 | 106.9 | **99** |

The docstruct rows predate 0.5.0. On the same 122 papers, WindowDiff / Pk is 0.4364 / 0.3551
for 0.5.0, 0.4326 / 0.3370 for 0.6.0 and 0.4315 / 0.3348 for 0.7.0; docstruct stays first. Of the
other tools only pymupdf4llm was rerun beside 0.7.0 (page chunks: 0.4771 / 0.4447).

No embedder, no relevance rule, nothing of ours in the gold. Two caveats: WindowDiff
punishes over-segmentation, so read it beside Pk; and unstructured's row covers 99 of
134 documents because it hard-failed on 35 (26%). Also, 57% of the gold sections are
shorter than our 200-word chunk floor, so DocStruct merges them by design.

Against a chance floor that places N boundaries at random
([`scripts/section_random_baseline.py`](https://github.com/CandyButcher27/DocStruct/blob/main/scripts/section_random_baseline.py), 122 docs),
DocStruct leads by +0.16 to +0.18 Pk — and **five of the seven chunkers do not clearly
beat random placement at their own chunk count**. The floor and the tool table are
currently computed on different document subsets, so the direction is safe and the
exact margin is not yet quotable.

### What we lose

- **Docling reads several kinds of documents better.** On held-out pages it is ahead on complex
  tables, headings of manuals and reading order of magazines
  ([table](#against-other-tools-by-kind-of-document)). Marker, which reads with a generative model, is ahead on scans
  and tables.
- **An LLM chunker beats us.** LumberChunker leads under `region` and `page` and ties
  under `span`. Its price: ~9,500 model calls on OHR-Bench, a hosted-model dependency,
  and chunks that change between runs (52 vs 55 on one paper at temperature 0).
- **Coverage and duplication** (0.5.0). On OHR-Bench, DocStruct keeps 0.9638 of the document's
  word instances at 1.13× duplication (second highest of eight, after Docling), against
  LangChain's 1.000 / 1.10. Our duplication comes from inline headers and separately
  emitted table chunks.
- **Context cost.** Five of our chunks hold 2,176 words against unstructured's 556 —
  3.9× the token bill, and at equal words that lead disappears.
- **Academic is our weakest domain** (0.5.0: span 0.457, 5th of 8, LumberChunker 0.535).
  We win overall by winning law and manuals.
- **A vision detector did not help.** We tested a YOLOv8/DocLayNet detector next to
  the geometry rules; it gave no significant retrieval gain (OHR-Bench: +0.0012 span,
  p=0.80; +0.0090 region, p=0.12) and worse section boundaries, so it was removed.

Summaries are in [`reports/`](https://github.com/CandyButcher27/DocStruct/blob/main/reports/); full runs with
per-question scores and config snapshots are in [`reports/` of tag `v0.7.0`](https://github.com/CandyButcher27/DocStruct/tree/v0.7.0/reports). The write-up is
[`paper/main.tex`](https://github.com/CandyButcher27/DocStruct/blob/main/paper/main.tex); corpora and checksums are
[`datasets/`](https://github.com/CandyButcher27/DocStruct/blob/main/datasets/); what was tried and abandoned is [`notes.md`](https://github.com/CandyButcher27/DocStruct/blob/main/notes.md).

**Known limits:**
- Columns are read one after the other when a clear gutter has prose on both sides. Still
  misread: columns of fewer than four lines, text beside a chart, and some unruled
  two-column text tables, which are read as columns.
- Answers spread over several pages are often missed with `parse()` chunks: the evidence is
  there but ranks below the first five. The smaller chunks of `rag()` find more of it.
- Unruled tables need at least one column of numbers or short codes. Lists of exhibits,
  tables whose cells are all prose, and tables with a single data row stay plain text.
  Two tables with no text between them can be read as one.
- Long filings take minutes: across 179 benchmark documents, the slowest was a 257-page
  10-K at 62 s on a GitHub Actions runner.

### Layout and link scores

The following scores use labelled pages held out from tuning.

| | Measure | Rules | With Heron |
|---|---|---|---|
| 60 research papers | paragraph in the right section, F1 | 0.729 | 0.806 |
| | caption to its figure or table, F1 | 0.830 | 0.855 |
| | "see Figure 3" to that figure, F1 | 0.873 | 0.883 |
| Magazines, newspapers | headings, F1 | 0.492 | 0.695 |
| | captions, F1 | 0.244 | 0.567 |
| Scanned letters, memos | headings, F1 | 0.401 | 0.581 |
| | captions, F1 | 0.125 | 0.299 (no clear change) |
| | headers and footers kept out | 0.234 | 0.724 |
| ChartQA (14 charts scored) | axis labels in the same chunk as the title | 0.277 | 0.349 (no clear change) |
| Forms in 6 languages | answer after question | 0.506 | 0.497 (no clear change) |
| Receipts | all | | the same |

On 123 company reports (TAT-DQA), Heron lowered span MRR from 0.728 to 0.712 and region MRR from 0.676 to 0.661.
On OHR-Bench, region Recall@5 fell from 0.808 to 0.796, while page MRR rose from 0.757 to 0.770
and page recall within 1,000 words rose from 0.818 to 0.844. FinanceBench showed no clear change.
Use Heron for document structure (sections, captions, headings). It does not reliably improve search.

The rows below the papers were measured before the latest heading and caption rules.

**Docling links the parts of papers better.** Average F1 of the three kinds of links, on the same 60 papers. Docling
does not link mentions itself, so we ran our mention rule on its output.

| Papers | Rules | With Heron | Docling |
|---|---|---|---|
| All 60 | 0.811 | 0.848 | **0.899** |
| 28 from the 7 journals the rules were tuned on | 0.875 | 0.893 | **0.915** |
| 32 from 7 other journals | 0.761 | 0.815 | **0.887** |

## How it works

```
PDF
 ├─ geometry/columns.py    gutters → columns, in reading order
 ├─ geometry/detector.py   pdfplumber rules → labelled proposals
 ├─ blocks.py              overlapping proposals: keep the most confident
 ├─ reading_order.py       tables + figures among the text; caption → target
 ├─ extraction/            block text + table grids (font-scaled word spacing)
 ├─ chunking/              header levels by font rank → section-aware chunks,
 │                         with a minimum-size floor on structural boundaries
 ├─ indexing/              sentence-transformers → ChromaDB
 └─ query/                 top-k chunks + section-path citations
```

**The chunk-size floor**: a structural boundary only *ends* a chunk once it already
holds `MIN_CHUNK_TOKENS` (200) words. Without it, a page of prose interleaved with three
figures becomes four tiny chunks that rank poorly. The 200/500 bounds were first chosen
on an internal corpus whose gold was later withdrawn, then re-swept on OHR-Bench and
PMC, where no other setting beats them significantly on retrieval.

Coordinates are **top-left** throughout (`y0` = top, y increasing downward), matching
pdfplumber, so geometry, extraction and visualization share one space. Chunk sizes are
counted in whitespace words, not tokenizer tokens — a real tokenizer would tie chunk boundaries to a model version and
break "same PDF in → same chunks out". All thresholds live in `config.py`, each with a
comment naming the measurement that chose it; values inherited from the v0 prototype
are flagged `# unvalidated`.

Deeper detail: [`gpt.md` §3](https://github.com/CandyButcher27/DocStruct/blob/main/gpt.md).

## Evaluation

Three layers in `docstruct.eval`, answering different questions:

- **Retrieval** — MRR / NDCG@k / Recall@k / Hit@1, plus context cost and paired
  bootstrap significance, against other chunkers. Relevance is selectable
  (`--relevance span|region|page`) because **one rule does not fit three corpora**.
- **Section boundaries** — Pk and WindowDiff against publisher-authored JATS, with no
  embedder and no relevance rule involved (`scripts/score_sections.py`).
- **Extraction fidelity** — coverage and duplication against raw pdfplumber text. No
  gold, no LLM; the document is its own reference, so it runs on any corpus.

Gold is never generated from the output of a tool being benchmarked. Our own
`(question, verbatim span)` generator reads each PDF's **raw text**
(`eval/qa_generator.py`, the only place this project talks to an LLM), and the
headline corpora use public gold that other people made.

### Reproducing the benchmark

```bash
python scripts/fetch_ohrbench.py                        # 95 docs, 3,558 questions

python -m docstruct.cli benchmark \
  --pdfs-dir data/ohrbench --qa data/qa/ohrbench.json \
  --relevance span \
  --cache-dir .bench_cache \
  --report-md reports/run.md --report-json reports/run.json
```

Run it once per relevance mode. DocStruct's block cache makes modes 2 and 3 cheap for
DocStruct; the baselines re-chunk every run. Before any
new corpus's first leaderboard, run `scripts/gold_reachability.py` — it reports what
fraction of the gold each rule can reach at all, identically for every tool, and warns
when the question is circular.

```bash
python scripts/fetch_pmc.py --per-journal 2 && python scripts/build_jats_gold.py && python scripts/score_sections.py
python scripts/coverage_report.py                       # extraction fidelity only
python scripts/ablate.py --name min300 --set MIN_CHUNK_TOKENS=300
python scripts/compare.py run docling slides --limit 2 --out docling.json   # other tools, by kind
```

`ablate.py` runs one adapter with `config` overrides applied, so a single chunking
change is measured without re-running the unaffected baselines. Method, traps and the
full protocol: [`gpt.md` §4](https://github.com/CandyButcher27/DocStruct/blob/main/gpt.md).

## Scope and limitations

- Best on digital papers, reports, manuals and books. Scans, forms, slides and magazines work,
  with more errors: see [scores by kind of document](#kinds-of-documents-measured).
- Handwriting is only as good as the OCR engine, which is poor on it. Charts give their labels,
  not their values. Formulas are not turned into LaTeX.
- Unruled tables are found from the positions of their words; a header that spans several
  columns stands in the first of them.
- Section hierarchy is font-driven, so it can conflate title, author and section
  headers.
- Rotated and margin text is filtered out of the reading flow.
- **The headline tables use one retrieval configuration** (`all-MiniLM-L6-v2` +
  BM25 + RRF, k=5). A sweep over three embedders (MiniLM, bge-base, e5-base) and three
  retrievers (dense, BM25, hybrid) keeps DocStruct first or tied among the tools tested that call no LLM
  under `span` and `region`. LumberChunker still leads `region` under dense and hybrid
  retrieval, and Docling leads `page` under dense retrieval
  ([`reports/sweep/summary.md`](https://github.com/CandyButcher27/DocStruct/blob/main/reports/sweep/summary.md)). Docling and LumberChunker
  were run with bge-base and e5-base only.
- Determinism holds for one Python version: 3.11 and 3.12+ can differ on tables
  ([why](https://github.com/CandyButcher27/DocStruct/blob/main/docs/API.md#determinism-precisely)).
- **The internal arXiv corpus and every number measured on it are withdrawn** — a
  re-fetch reused `docN.pdf` filenames for different papers, so its gold no longer
  matches its PDFs (`notes.md` Stage 24). Gold is being regenerated.

## Project layout

```
docstruct/          the library (geometry, chunking, eval, cli)
tests/              pytest suite
scripts/            corpus fetching, scoring, and the single-tool ablation runner
tools/annotate.html browser UI for correcting detection ground truth
reports/            benchmark summaries; raw per-question files up to 0.7.0 are in tag v0.7.0
paper/              the ICON 2026 paper (main.tex + refs.bib)
notes.md            chronological engineering log
gpt.md              whole-project overview: aim, design, evaluation, findings
ROADMAP.md          current work queue
```

## Development

```bash
pip install uv
uv venv && uv pip install -e ".[all,dev]"
uv run pytest -q                                     # ~2 min
```

Tests that need optional extras, real PDFs or an LLM self-skip when those are absent,
so the suite stays green on a bare core install.

Contributions are welcome, with one standing rule: **any change to chunking, reading
order or extraction must be measured** with `scripts/ablate.py` against the numbers in
`reports/` before it is claimed as an improvement.
Several elegant changes in this project's history measured worse and were turned off;
that is recorded in [`gpt.md` §7](https://github.com/CandyButcher27/DocStruct/blob/main/gpt.md) and [`notes.md`](https://github.com/CandyButcher27/DocStruct/blob/main/notes.md) so nobody re-proposes
them blind.

## Citation

DocStruct was presented at ICON 2026 (poster). If you use it, please cite:

```bibtex
@inproceedings{srivastava2026docstruct,
  title     = {{DocStruct}: Layout-Aware {PDF} Chunking for Structured Document Retrieval},
  author    = {Srivastava, Aryaman and Malapati, Aruna and Gavankar, Chetana},
  booktitle = {Proceedings of the International Conference on Natural Language Processing (ICON)},
  year      = {2026}
}
```

## License

DocStruct is MIT, and so is everything you need for `docstruct.parse()` apart from its
two permissively licensed dependencies. Some optional extras are not permissive:
`[viz]`, `[benchmark]` and `[all]` install PyMuPDF, which is AGPL-3.0 or commercial
([Artifex](https://pymupdf.io/licensing)). Check those terms before you ship a product
that includes them.

The benchmark questions in `data/qa/` keep the licences of their sources, listed per
document in `reports/*_manifest.json`. Two are stricter than MIT: `uda.json` is adapted
from [UDA-QA](https://huggingface.co/datasets/qinchuanhui/UDA-QA) and stays CC-BY-SA-4.0,
and `mmlongbench.json` is adapted from
[MMLongBench-Doc](https://github.com/mayubo2333/MMLongBench-Doc) and stays CC-BY-NC-4.0.

MIT — see [LICENSE](https://github.com/CandyButcher27/DocStruct/blob/main/LICENSE).
