# Changelog

All notable changes are documented here. This project adheres to
[Semantic Versioning](https://semver.org/).

## [0.9.0] - 2026-12-27

Chunks change for some documents: about a quarter or more of the files in our five search sets. Parse your documents again
if you compare chunks or keep them in an index.

### Added
- `rag(embeddings=True)`: search by meaning and by words, with a small local model (`retrieval` extra). Off by default.
- `parse(layout="heron")`: an optional layout model for headings, captions, page headers and footers (`layout` extra). Off by default.
- `docstruct-rag` on npm: the same results in Node.js, through uv.
- `Document.structure()` links steps whose label is a caption, and "Figure 2A", "Figs. 2 and 3".

### Fixed
- `rag(rerank=True)` returned at most 20 chunks and found less than without it. It now reads 100, and the others follow.
- Arabic, Hebrew and other right-to-left text came out reversed.
- Letters without a readable code no longer appear as "(cid:12)" where the PDF says what they are.
- More headings are found: larger type in another typeface, and bold sub-headings right under a heading.
- Captions inside a figure or table area are found and linked.

## [0.8.0] - 2026-12-26

### Added
- Scanned pages: `extraction_backend="paddleocr"`, `"tesseract"` or a function, with `languages`.
  Only pages that need it are read. Install the `ocr` extra.
- `Rag.chunks` and `Document.records()`: chunks as dicts with pages, section and source regions.
- `Document.fields`: the fields and checkboxes of a fillable form, which were lost before, or
  "label: value" pairs. Text typed on a page in a viewer and pinned notes are read too.
- A presentation gives one chunk per slide.
- Chunk metadata `contains` (steps, warning) and `refers_to` (the chunk of "Table 3").
- Hindi, Tamil and Telugu: search keeps vowel signs, and captions are recognised.
- `docstruct run --extraction-backend --languages --format records`.
- `Document.structure()`, `to_structure_json()` and `docstruct run --format structure`: elements and the relations
  between them (section, caption, mention, warning, next step).
- `Document.tables_html`, `Block.table_spans` and `Block.header_rows`: merged cells and headers of tables.
- Tables of words, without numbers or rules, are found.
- Tables with borders drawn in pieces, or with one boxed row, are found. Titles above a table stay outside it.

### Changed
- Page headers, footers and page numbers have the block label `furniture` and are left out of
  `Document.text`. Chunks hold a running header once and no page numbers.
- A table that goes on over pages is one table, and a long one is split between rows with its
  header repeated. Footnotes go into the chunk of their table.
- Words on a chart belong to its figure and go into the chunk of its caption.
- Tables with three rules and no numbers are found.
- More headings are found: bold LaTeX fonts, numbered headings in bold or italic, small bold capitals.
- Digital reports: headings in another typeface and titles at the top of a page are kept, names of reports and link
  bars at the edge are left out.
- Scans: headings of several lines, white type on dark bands, and more page headers and footers are recognised.
- Text at a photo or on top of a chart is a caption, also without "Figure 1".
- Chunks change on most PDFs, so rebuild existing indexes.

### Fixed
- Characters in the overlap of two tight lines were read twice.

## [0.7.1] - 2026-12-25

### Added
- Benchmark adapter `pymupdf4llm_chunks` for pymupdf4llm's section-aware `to_chunks()`.

### Fixed
- The README compared DocStruct only with pymupdf4llm's page chunks. It now has both.

## [0.7.0] - 2026-12-24

### Added
- `docstruct.rag("file.pdf")`: search a PDF and build a prompt for any LLM. It needs only the
  core install and downloads no model. `rerank=True` adds a small local model.
- `SPLIT_BLOCK_WORDS` cuts long text blocks at line ends (off in `parse()`).
- Tables without ruled lines, or with only some, are found from the positions of their
  words. They appear in `Document.tables` and as Markdown tables, with a label column,
  number columns, header rows, `$`, `%` and parentheses joined to their number, and wrapped
  labels joined. Tables whose rules only shade bands or leave out the labels get the same
  grid.

### Changed
- A `table` chunk opens with its caption or, without one, with up to `TABLE_CONTEXT_TOKENS`
  (40) words that stand before the table on its page. A table caption no longer makes a
  `figure_caption` chunk of its own. Rows read as they do on the page. Chunks change on most
  PDFs that hold tables, so rebuild existing indexes.
- `TABLE_TEXT_STRATEGY_FALLBACK` is gone; the new detection replaces it.

### Fixed
- On pages of mostly small print, normal paragraphs were taken for headings, so later chunks
  carried a sentence as their section name.
- Citations and `docstruct run` counted pages from 0. They now count from 1, like PDF viewers.
  `page_num`, `page_end` and exported metadata still count from 0.
- A PDF with an incomplete ICC colour profile (no `/N`) was rejected as corrupt. It is
  now read.
- Subscripts and superscripts stay with the character they follow ("H2 supply"). Before,
  many landed at the end of the line or inside another word. Text changes on most
  scientific PDFs, so rebuild existing indexes.
- Pages set in the bitmap (Type 3) fonts of old LaTeX files gave no text when the font
  turned its glyphs upside down and the page turned them back.
- Text beside or below a table is no longer lost when its block overlaps the table.
- Text inside a table is no longer repeated in a text block.
- Shaded paragraphs, chart bars and page decoration are no longer reported as tables.

## [0.6.0] - 2026-12-24

### Changed
- Pages with two or more columns are read column by column. Before, words at the same
  height were joined across the gutter and the columns came out mixed. On one-column
  pages, short headings no longer move ahead of their paragraphs. Chunks change on most
  PDFs, so rebuild existing indexes.
- Bibliographies are kept as chunks of type `references`; before, they were dropped. Use
  `config={"KEEP_REFERENCES": False}` for the old behaviour, or filter on `chunk_type`.
- `MULTI_COLUMN`, `BAND_SPLIT` and `XY_CUT` are gone; column splitting replaces them.

### Fixed
- `parse_many` could hang for ever on Linux when other threads were running. Its workers now
  start the way they do on Windows and macOS, so a script must call it under
  `if __name__ == "__main__":`.

### Added
- `Chunk.page_end`, the last page a chunk's text comes from. It is also in `to_json()`, in
  `to_jsonl()`, LangChain and LlamaIndex metadata, and in retriever citations
  ("pages 3-4"). Before, a chunk that crossed a page break named only its first page.

## [0.5.0] - 2026-12-24

First packaged release.

### Changed
- `parse()` reads each page once and releases it, clips only the text inside a block and
  builds only the fields it uses. A 197-page filing went from 143 s to 60 s on the same
  laptop, and from 1,383 MB to 70 MB peak memory. Output is byte-identical.
- `on_page` now fires for every page of the PDF as it is processed; before, it fired
  after detection and skipped pages with no content.
- **Distribution renamed to `docstruct-rag`.** The name `docstruct` was already taken
  on PyPI by an unrelated document-tree package (smrt-co, last released 2023-06-22).
  **The import name is unchanged**: `pip install docstruct-rag`, then `import docstruct`.
- `__version__` now resolves against the new distribution name, with the old name kept
  as a fallback for pre-rename editable installs. Before this it reported
  `0.0.0.dev0` on a clean install.
- `__version__` is single-sourced from installed package metadata.
- Library logging: a `NullHandler` is installed on the `docstruct` logger.
- Recognize appendix (`A.`, `A.1`) and Roman-numeral (`IV.`, `IX.1`) section
  numbering when assigning header depth.

### Removed
- The optional YOLOv8/DocLayNet vision detector: the `weights=` argument, the
  `--weights` flags and the `[model]` extra. It gave no measured retrieval gain, did
  worse than geometry alone on section boundaries, and needed an AGPL dependency.
  With it go `run_pipeline(pipeline_mode=, model_detector=)`, `Source`,
  `Block.source`, `ConfidenceBreakdown.model_score`, and the `mode`, `matched` and
  `unmatched_*` diagnostics. Chunks are unchanged.
- The empty `[eval]` extra; `[all]` no longer installs pytest.

### Fixed
- Only DocStruct's own settings are read from `.env`. Before, a `.env` in the working folder
  could set a proxy or a certificate file and so receive an API key.
- A cached parse no longer returns a password-protected PDF without its password.
  Passing `password` turns the cache off for that call. Entries from older versions are
  ignored, and a damaged or busy cache file counts as a miss.
- `config=` stays local to its call: other threads no longer see it, and nested calls no
  longer deadlock.
- Pages whose origin is not (0, 0), or whose MediaBox is inverted, are read in full.
- Damaged PDFs raise `InvalidPDFError` instead of pdfminer or pdfplumber errors, and so do
  missing files, folders and PDFs with no pages.
- `pages` counts blank pages. Pages of sideways text, which is still not read, are listed
  in the new `rotated_pages` diagnostic.
- Table finding is skipped, with a warning, on pages above `TABLE_MAX_INTERSECTIONS` ruled
  crossings; a 2 KB page could take 30 s or more.
- `parse_many` cancels queued work after the first error.
- Text after a references heading is dropped only if it reads like citations. Before,
  appendices, conclusions placed there by reading order, and any section whose heading
  began with "References" were lost. No chunk is a pure copy of the previous one's end.
- Indexing a `doc_id` again replaces that document instead of keeping the old text. A
  second document without a `doc_id` raises `ValueError`. `docstruct index` now stores
  the full path, so rebuild indexes made with relative paths.
- In-memory stores no longer share one collection, more than 5,461 chunks can be
  indexed at once, and hybrid search sees documents added after its first query.
- `run --out`, `visualize`, `export-annotations` and the `Document` export methods
  refuse to write over the input PDF.
- Exported ids in JSONL, LangChain and LlamaIndex are unique per document. An edited file
  gets new ids, so delete its old entries by `source` first.
- `to_langchain()` leaves out unset `section_h*` keys, which Chroma rejected as `None`.
- Markdown and `Document.tables` keep the table text that an incomplete ruled grid
  misses, and Markdown cells escape pipes, backslashes and newlines.
- The CLI prints one error line and exits 1 for a bad PDF or path. `index` accepts
  folders, `--db` defaults to `./chroma`, and `benchmark` no longer overwrites reports.
- The evaluation LLM client refuses plain `http` to other machines and never resends its
  key on a redirect.
- `mean_confidence` rounds the same way on Python 3.11 and 3.12+.
- Graphic clusters now merge to a fixed point (order-independent figure regions).

### Added
- `parse_bytes(data, name=...)` — parse a PDF held in memory, for HTTP uploads and
  object stores. Raises `InvalidPDFError` immediately on a missing `%PDF` header.
- `parse_many(paths, workers=, on_error=)` — batch parsing across processes, yielding
  `(path, Document | Exception)`. `on_error="return"` keeps a corpus job alive when a
  single document fails.
- `Document.to_langchain()` and `Document.to_llamaindex()` — hand-off to both
  frameworks with the section path carried in metadata. Optional imports; each raises
  an `ImportError` naming the package to install.
- `Document.to_jsonl()` — one `{id, text, metadata}` object per line.
- `Document.stats()` — chunk, page and word counts before indexing.
- Chunk metadata is flat and JSON-safe by contract, with a test pinning it: vector
  stores reject nested values, so a regression would surface at the user's ingest call
  rather than near this code.
- `scripts/verify_determinism.py` — corpus-scale determinism check, one subprocess per
  parse. Measured: 95/95 OHR-Bench documents byte-identical across independent
  processes, 5,810 chunks per run.
- `docs/API.md` — full API reference, including what determinism does and does not
  guarantee.
- Optional extras: `[langchain]`, `[llamaindex]`.
- Typed exception hierarchy (`DocStructError`, `InvalidPDFError`,
  `EncryptedPDFError`, `EmptyDocumentError`) and a shared `open_pdf` helper; every
  PDF-open site routes through it, so callers no longer catch pdfminer internals.
- `parse()` accepts `str | Path` and a `password=` for encrypted PDFs.
- Scanned/image-only diagnostic: `diagnostics["likely_scanned"]` plus a warning
  pointing at deterministic OCR pre-processing (`ocrmypdf`).
- `Document.tables`, `Document.figures`, `Document.to_markdown(path)`; Markdown now
  escapes control characters and renders figure placeholders.
- CLI `run --format json|md|text --out` turns the CLI into a converter.
- `run_pipeline` and `PipelineResult` are now public re-exports.
- `py.typed` marker; the package is typed for downstream checkers.
- Golden determinism test and a malformed-PDF fuzz corpus; graphic-clustering
  primitive cap so pathological pages can't hang.
- GitHub Actions CI (test matrix + wheel build / `twine check`).
- Config-gated, default-off features awaiting ablation before they are enabled:
  `STRIP_PAGE_FURNITURE`, `DEDUPE_CHARS`,
  `DEHYPHENATE`, `NORMALIZE_TEXT`, `FIGURE_OVERLAP_BY_AREA`,
  `TABLE_TEXT_STRATEGY_FALLBACK`, `TABLE_SERIALIZATION`, `TABLE_SPLIT_ROWS`,
  `TABLE_SETTINGS`, `HEADER_RANK_BY_WEIGHT`, `KEEP_REFERENCES`,
  `LABEL_AWARE_CONTAINMENT`.

### Performance
- `parse()` reads each page once and then releases it: about 3 times faster on 179
  benchmark documents, and 70 MB instead of 1.4 GB on a 197-page filing.
  `on_page` now fires for every page.

### Known limitations
- Two-column pages are not read column by column: text is mixed across the gutter.
- Full-width elements above a two-column body can sort after it.
- Chunks can differ between `pdfplumber` versions. The minimum is now 0.11.7.
- Output can differ between Python 3.11 and 3.12+ on some tables, because pdfplumber
  averages table edges with the built-in `sum()`. See `docs/API.md`.
- Long filings take minutes: the slowest of 179 benchmark documents, a 257-page 10-K,
  took 62 s on a GitHub Actions runner.
- Born-digital PDFs only. No OCR.
