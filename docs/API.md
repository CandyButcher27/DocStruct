# DocStruct API

`pip install docstruct-rag` → `import docstruct`

The distribution is **`docstruct-rag`** because `docstruct` was already taken on PyPI
(an unrelated document-tree package by smrt-co, last released 2023-06-22). The import
name is unchanged. Distribution name and import name need not match — the same way
`pip install scikit-learn` gives you `import sklearn`.

---

## Install

```bash
pip install docstruct-rag                    # core: no model, no network
pip install "docstruct-rag[ocr]"             # + scanned pages with extraction_backend="paddleocr"
pip install "docstruct-rag[retrieval]"       # + docstruct index / query
pip install "docstruct-rag[viz]"             # + docstruct visualize
pip install "docstruct-rag[langchain]"       # + Document.to_langchain()
pip install "docstruct-rag[llamaindex]"      # + Document.to_llamaindex()
pip install "docstruct-rag[all]"             # everything, including benchmark tooling
```

The core install has two dependencies: `pdfplumber` and `numpy`. That is deliberate —
the contract is *fully local, no network at parse time*, and every optional path is
behind an extra so the base case stays small.

---

## The 30-second version

```python
import docstruct

doc = docstruct.parse("paper.pdf")

doc.text                    # whole document in reading order
doc.markdown                # headings, tables and captions preserved
doc.chunks                  # retrieval-ready units, each with a section path

for chunk in doc:           # Document is iterable over its chunks
    print(chunk.section_path.h1, "|", chunk.content[:60])
```

Same PDF in, same chunks out. No LLM is called anywhere on this path.

---

## Entry points

### `rag(pdf, *, rerank=False, embeddings=False, **options) -> Rag`

From a PDF, or a list of them, to a prompt for any LLM. `options` are those of `parse`.

```python
pdf = docstruct.rag("report.pdf")

pdf.search(question, max_words=6000)   # list[Passage], best first
pdf.prompt(question, max_words=6000)   # question + numbered passages, as one string
pdf.ask(question, llm, max_words=6000) # llm(prompt); llm is any function str -> str
pdf.documents                          # the parsed Documents
pdf.chunks                             # every chunk as a dict, see Document.records()
```

A `Passage` has `.text`, `.citation` ("report.pdf, page 4, Results"), `.score`, `.source` and
`.chunk`. `max_words` counts the passages, about 8,000
tokens by default; lower it for a small model. The last passage is cut to stay inside it; `.chunk.content` is the whole text.

For example, with the Anthropic SDK:

```python
import anthropic

client = anthropic.Anthropic()

def my_llm(prompt):
    reply = client.messages.create(model="claude-opus-5-6", max_tokens=4000,
                                   messages=[{"role": "user", "content": prompt}])
    return "".join(b.text for b in reply.content if b.type == "text")
```

`embeddings=True` combines word search with search by meaning. It needs `docstruct-rag[retrieval]`
and downloads about 90 MB on first use. On held-out questions, the fraction of evidence found
within 6,000 words changed from 0.534 to 0.670 on FinanceBench, 0.923 to 0.983 on UDA,
0.978 to 0.980 on TAT-DQA and 0.848 to 0.845 on OHR-Bench. `.score` is the reciprocal rank fusion score.

`rerank=True` reorders the first 100 matches with a local model, using the combined ranking
if embeddings are enabled. It needs `docstruct-rag[retrieval]`, downloads the model on first use
and takes seconds per question on a CPU. Adding reranking to word search changed evidence
recall within 6,000 words from 0.534 to 0.603 on FinanceBench (an uncertain gain)
and from 0.923 to 0.924 on UDA.

By default, search matches words (BM25), so ask with the words the document uses. Documents shorter than
`max_words` are passed whole. Chunks are smaller here than in `parse` (50 to 150 words, not 200
to 500), so more places in the document fit in the prompt; set `config` to change that. If no word of the question occurs, you get the start of the text by default or matches by meaning with embeddings.
A PDF without text raises `EmptyDocumentError`.

### `parse(pdf_path, **options) -> Document`

The main entry point.

```python
doc = docstruct.parse(
    "paper.pdf",
    cache_dir=".cache",               # cache parsed blocks by content hash
    password="secret",                # encrypted PDF (never cached)
    extraction_backend="paddleocr",   # read scanned pages; also "tesseract" or a function
    languages=["en"],                 # for the OCR engine
    layout="heron",                   # optional layout model; also a function
    config={"MIN_CHUNK_TOKENS": 300}, # per-call config override, thread-safe
    on_page=lambda i, n: print(i, n), # progress callback, every page
)
```

`config` overrides anything in `docstruct/config.py` for this call only — no global
mutation, so two threads can parse with different settings.

Passing `password` turns `cache_dir` off for that call. Cache files are plain JSON, so
the text of a protected document is never written there, and a cache hit can never stand
in for the password check.

#### Layout model

Off by default. `layout="heron"` lets [Docling's Heron model](https://huggingface.co/docling-project/docling-layout-heron-onnx)
(Apache-2.0) say which regions are headings, captions, tables, pictures, and page headers and footers.
The words, their order and everything after that still come from rules, and no word is added or lost. It needs
`pip install "docstruct-rag[layout]"`, runs on the CPU (about 2 seconds a page on a laptop) and downloads its
171 MB once to `~/.cache/docstruct`, checked against a fixed SHA-256. For a machine without internet, copy
`model.onnx` there and set `DOCSTRUCT_MODELS` to its folder.

Forms keep the grouping of the rules. Pages with many amounts of money, and pages that are one large
photo, keep the result of the rules; `diagnostics["layout_skipped"]` counts the pages that never went to the model.

`layout` can also be your own function: it gets the page image and the page index and returns
`(label, score, x0, y0, x1, y1)` for each region, with coordinates from 0 to 1.

#### Scanned pages

Without `extraction_backend` nothing is read by OCR, and a scan gives an empty document with
`diagnostics["likely_scanned"]`. With it, a page is read when it has no text ("scanned"), when
its text is unreadable, as with old Indian fonts ("garbled"), or when a large picture without
text of its own is on it ("images"). `diagnostics["ocr"]` lists the pages with the reason, the
angle the page was turned by, the number of words and the mean confidence.

| Backend | Needs | Languages |
|---|---|---|
| `"paddleocr"` | the `ocr` extra; downloads its models on first use | en, zh, European languages, Tamil, Telugu; Devanagari poorly |
| `"tesseract"` | the `ocr` extra, the `tesseract` program and its language files | 100+, Hindi, Tamil and Telugu among them |
| a function | the `ocr` extra | yours |

A function gets a PIL image and the languages, and returns `docstruct.ocr.Word` objects:

```python
from docstruct.ocr import Word

def my_ocr(image, languages):
    return [Word("Hello", x0=10, top=12, x1=80, bottom=30, confidence=0.98, line=0)]
```

`line` is the same number for the words of one printed line.

### `parse_bytes(data, *, name="<bytes>", **options) -> Document`

For when you have bytes and not a path — an HTTP upload, an S3 object, a database blob.

```python
@app.post("/parse")
def handler(upload):
    doc = docstruct.parse_bytes(upload.read(), name=upload.filename)
    return doc.to_jsonl()
```

Raises `InvalidPDFError` immediately if the first 1 KB has no `%PDF` header, rather than
failing deeper in the pipeline with a less useful message.

> **Honest note:** this writes one temporary file and deletes it. The pipeline is
> path-oriented throughout, because the cache keys on the file, so it is not zero-copy. It saves you the temp-file dance, not the disk write.

### `parse_many(paths, *, workers=None, on_error="raise", **options)`

Batch parsing across **processes** (not threads — parsing is CPU-bound and would
serialise on the GIL). Yields `(path, Document)` pairs in completion order.

```python
for path, doc in docstruct.parse_many(glob.glob("corpus/*.pdf"), workers=8,
                                      on_error="return"):
    if isinstance(doc, Exception):
        log.warning("%s failed: %s", path, doc)
        continue
    index(doc.to_langchain())
```

`on_error="return"` yields the exception in place of the Document. Use it for real
corpora: one malformed PDF in 500 should not lose the other 499.

Stopping early, whether by an error under `on_error="raise"` or a `break`, cancels the
documents still queued and waits only for those already running.

Options are pickled to the worker processes, so `on_page` must be a module-level function
here, not a lambda, and it runs in the worker.

In a script, call `parse_many` under `if __name__ == "__main__":`, on Linux too: each worker
imports the script when it starts.

Results arrive out of order. Each *document's* chunks are still deterministic; it is
only the batch iteration order that varies.

---

## `Document`

### Views over the text

| Member | Type | What it gives you |
|---|---|---|
| `.text` | `str` | Whole document, blocks in reading order |
| `.markdown` | `str` | Headings as `#`, tables as pipe tables, captions kept |
| `.chunks` | `list[Chunk]` | The retrieval units |
| `.blocks` | `list[Block]` | Pre-chunking layout regions, with bboxes and confidence |
| `.pages()` | `dict[int, str]` | Text keyed by page number |
| `.sections()` | `list[str]` | Section paths in document order |
| `.tables` | `list[(rows, page, section)]` | Tables as cell grids, ruled or not. When neither the rules nor the word positions give columns, each row is one text line in a single cell |
| `.fields` | `list[dict]` | Form entries with `name`, `value`, `page` and `bbox`: the fields of a fillable form (a checkbox is ☑ or ☐; `name` is the printed label, `field` the internal name), or the "label: value" pairs of a page laid out as a form |
| `.figures` | `list[(page, bbox)]` | Figure regions |
| `.chunks_of_type(t)` | `list[Chunk]` | Filter by `text`/`table`/`figure`/`figure_caption`/`abstract`/`references` |
| `.diagnostics` | `dict` | `pages` (all pages, blank ones included), `n_blocks`, `n_chunks`, `likely_scanned`, and `rotated_pages` when there are any |

`len(doc)` is the chunk count and `iter(doc)` iterates chunks, so `for c in doc:` works.

### Export

| Method | Output |
|---|---|
| `.records()` | One dict per chunk with its pages, section and source regions, see below |
| `.to_dict()` | Plain dict — path, diagnostics, chunks |
| `.to_json(path=None, indent=2)` | JSON string, optionally written to disk |
| `.to_jsonl(path=None)` | One `{id, text, metadata}` object per line |
| `.structure()` | Dict of elements and the relations between them, see below |
| `.to_structure_json(path=None)` | The same as a JSON string, optionally written |
| `.to_markdown(path=None)` | Markdown string, optionally written |
| `.stats()` | Counts: chunks, pages, word totals, chunks by type |

A write to the input PDF itself is refused with `shutil.SameFileError`; any other existing
file is overwritten.

#### Records

```python
{
  "id": "chunk_0007",
  "text": "...",
  "type": "table",
  "section": ["Financial Results", "Revenue"],
  "page_start": 12, "page_end": 13,             # counted from 1
  "metadata": {"source": "annual_report.pdf", "mean_confidence": 0.81, ...},
  "source_regions": [{"page": 12, "bbox": [x0, top, x1, bottom], "type": "table"}, ...],
}
```

Boxes are in points from the top left corner of the page as it is in the file, also when a
crooked scan was levelled. `metadata` can also hold:

- `contains`: `"steps"` and `"warning"`
- `refers_to`: `{"Table 3": "chunk_0012"}`, the chunks its text points to
- `fields`: form entries inside the chunk
- `ocr_confidence`: mean confidence of the OCR engine on the pages of the chunk

#### Structure and relations

`.structure()` says how the parts of a document belong together: which heading an element stands
under, which figure a caption names, what "see Table 3" points to. On the command line it is
`docstruct run manual.pdf --format structure --out manual.json`.

```python
{
  "source": "manual.pdf",
  "pages": [{"page": 1, "width": 612.0, "height": 792.0, "elements": ["block_0000", ...]}, ...],
  "elements": [
    {"id": "block_0003", "type": "heading", "text": "2 Cleaning", "page": 1,
     "bbox": [x0, top, x1, bottom], "order": 3, "level": 1},
    {"id": "block_0004", "type": "warning", "text": "WARNING: hot surface.", ...},
    {"id": "block_0005", "type": "list", "text": "1. Open the lid, see Figure 2.", ...,
     "marker": "1.", "depth": 0,
     "items": [{"marker": "1.", "depth": 0, "text": "Open the lid, see Figure 2."}]},
  ],
  "relations": [
    {"type": "section_of", "from": "block_0003", "to": "block_0004"},
    {"type": "refers_to", "from": "block_0005", "to": "block_0007", "text": "Figure 2"},
    {"type": "warns", "from": "block_0004", "to": "block_0005"},
  ],
}
```

`type` is `heading`, `text`, `list`, `table`, `figure`, `caption`, `warning`, `header_footer` or
`form_field`. Elements are in reading order, pages count from 1, boxes are those of `.records()`,
and a key that does not apply is left out. By type, an element can also have:

- heading: `level`
- list, and a warning with a list in it: `items`, and `marker` and `depth` of the outermost items.
  Depth comes from the kind of the marker (1. then a. then i.), not from the indent
- table: `rows`, `header_rows`, `spans`, and `context`, the id of the text right before it when that
  text names the table or ends with a colon
- form_field: `name`, `value`, and `checked` for a box to tick. The same words are also in the
  block they were read from
- any block that goes on over a page break: `regions`, a page and box for each part. It is listed on
  its first page only

| Relation | From | To |
|---|---|---|
| `section_of` | heading | each element right under it, and each direct subheading |
| `caption_of` | caption | its figure or table |
| `refers_to` | element that says "Figure 3" or "Section 4.1" (`text`) | the figure or table, its caption if that has none, or the heading |
| `warns` | warning, or a heading such as "Caution" | the step after it in the section, or else the step before it |
| `next_step` | step | the next step, when it is another element |

A page that no block begins on has no `width` and `height`.

### Framework hand-off

```python
docs  = doc.to_langchain()    # list[langchain_core.documents.Document]
nodes = doc.to_llamaindex()   # list[llama_index.core.schema.TextNode]
```

Both carry the **section path in metadata**, which is the entire point: a retriever can
then filter by section, or show the user which section an answer came from. A
fixed-size splitter cannot tell it that, because it never knew.

Neither framework is a hard dependency. Calling these without the package installed
raises `ImportError` naming exactly what to `pip install`.

### Exported ids

`chunk.chunk_id` restarts at `chunk_0000` in every document. The ids in `.to_jsonl()`,
`.to_langchain()` and `.to_llamaindex()` are `<digest>:chunk_0000`, where the digest covers
the document path and its chunk text, so several documents can share one store. A changed
file therefore gets new ids: delete its old entries by `source` before adding it again.

### Chunk metadata

Every exported chunk carries this, flat:

```python
{
  "source":        "paper.pdf",
  "chunk_type":    "text",
  "page":          4,
  "reading_order": 12,
  "section_h1":    "Method",
  "section_h2":    "Architecture Overview",
  "section_path":  "Method > Architecture Overview",
}
```

A section level that is not set (`section_h3` here) is left out.
When enough bookmarks match the printed headings, `section_path` uses up to three outline levels and keeps the deepest title.
Pass `config={"OUTLINE_SECTIONS": False}` to use font size and numbering alone.

**Flat on purpose.** Chroma, Pinecone and most vector stores reject nested metadata
values and `None`, and either one here would fail at the user's ingest call rather than
anywhere near our code. There is a test pinning this.

---

## CLI

```bash
docstruct run paper.pdf                            # chunk and print
docstruct run scan.pdf --extraction-backend tesseract --languages hi,en --format records --out chunks.json
docstruct index corpus/ --db ./chroma              # build a vector index
docstruct query "how does X work?" --db ./chroma   # retrieve
docstruct visualize paper.pdf --out boxes.pdf      # copy of the PDF with blocks drawn on it
docstruct benchmark --pdfs-dir data/ --qa gold.json   # leaderboard
```

- `index` takes PDF files and folders; a folder is searched with its subfolders. A file is
  stored under its full path, so indexing it again replaces its chunks. A PDF that cannot
  be read is reported and skipped, and the exit code is then 1.
- `--db` defaults to `./chroma` for both `index` and `query`.
- A bad PDF or path prints one `error: ...` line on stderr and exits with code 1.
- `benchmark` writes a new `reports/benchmark_<n>.md` and `.json` unless `--report-md` and
  `--report-json` name other files.
- No command writes over its input PDF.

`python -m docstruct.cli` always works; the `docstruct` shim can go stale if the
project directory moves.

---

## Exceptions

All inherit `DocStructError`, so one `except` catches everything:

| Exception | Raised when |
|---|---|
| `InvalidPDFError` | Not a PDF, structurally corrupt, or the path is missing, unreadable or a directory |
| `EncryptedPDFError` | Password-protected and no/wrong password |
| `EmptyDocumentError` | Never raised by DocStruct; there for your code to raise |

**A scan is not an error.** Without `extraction_backend` a scanned page has no text to read.
Such a document parses normally, with a logged warning and `doc.diagnostics["likely_scanned"]`
set to `True` when fewer than half of its pages have text. Check that flag, or pass a backend.
An OCR engine that is missing or fails raises `ExtractionBackendError`. To treat a scan as an
error yourself:

```python
if doc.diagnostics["likely_scanned"]:
    raise docstruct.EmptyDocumentError(doc.path)
```

**Sideways text is skipped.** Only upright text is extracted, which keeps margin stamps out
of the chunks. A page whose text is mostly sideways therefore loses it; such pages are
listed (0-based) in `doc.diagnostics["rotated_pages"]` and logged as a warning. The key is
absent when there are none.

---

## Determinism, precisely

The guarantee is: **the same PDF, DocStruct version, config, Python version and
dependency versions → the same chunks**, including chunk ids, boundaries, ordering and section paths.

Verify it yourself:

```bash
python scripts/verify_determinism.py --pdfs-dir data/ohrbench --runs 2
```

That parses every document twice in **separate processes** and compares content
hashes. A single-process check cannot see anything that varies across process
boundaries.

With `layout="heron"`, 24 OHR-Bench documents (10 papers, 14 company reports) gave the same chunk text, section
and type on Linux, Windows and macOS. Bounding boxes were the same on Linux and Windows; on macOS (ARM) some differed at the first
decimal of a point in 9 of the documents. A region whose score lies right at the limit could still change sides between processors.

What the guarantee does *not* cover:
- **Across versions.** A release that changes chunking changes chunk boundaries. Pin
  the version if you keep an index around.
- **Across dependency versions.** Text comes from pdfplumber and pdfminer.six. On one
  14-page paper, pdfplumber 0.11.0 gave 52 chunks where 0.11.11 gave 53, so the minimum
  is 0.11.7, the oldest version whose chunk text matched 0.11.11 on that paper.
  Pin both packages if you keep an index around.
- **Across Python 3.11 and 3.12+.** pdfplumber averages table edges with the built-in
  `sum()`, which rounds floats differently from 3.12 on. A table box can move by less
  than 1e-12 points, and a cell sitting exactly on an edge can gain or lose its text. Build
  and refresh an index on one side of that line.

---

## Design notes

**Why config is a dict and not a `ParseConfig` object.** A typed config was designed and
deliberately not built — see `gpt.md` §7. Threading a frozen dataclass through
every function is a large refactor whose only payoff is autocomplete, and the per-call
override dict already gives thread safety. Revisit if the option count grows.

**Why chunks can exceed a size limit.** Chunk assembly uses a size *floor*
(`MIN_CHUNK_TOKENS`), not a ceiling. Structural boundaries are crossed when the content
so far is too small to stand alone. That single decision is worth +0.043 MRR against
flushing on every boundary — the largest measured gain in the system.

---

## What is deliberately not here

- **No OCR of our own.** An engine is plugged in with `extraction_backend`; DocStruct works out
  the structure from the words it returns.
- **No generation.** DocStruct stops at chunks. It is not a RAG framework.
- **No LLM anywhere on the parse path.** This is the contract. The only models are those of the
  OCR engine you pick, for pages that need it, and a layout model that finds regions, if you switch it on.
- **No async API.** Parsing is CPU-bound; `parse_many` with processes is the right
  parallelism. An `async def` wrapper around blocking CPU work would be theatre.
