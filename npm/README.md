# docstruct-rag

Split PDFs into chunks that follow the document's own structure, for retrieval (RAG). Local, no LLM, and the same PDF always gives the same chunks.

This package is a thin wrapper around the Python package [docstruct-rag](https://pypi.org/project/docstruct-rag/) 0.8.0 and returns the same chunks. It has no npm dependencies.

## Install

```bash
npm install docstruct-rag
```

You also need [uv](https://docs.astral.sh/uv/getting-started/installation/). On first use, uv downloads the Python package, and Python 3.11 or newer if the machine has none. After that it can work offline.

To use your own Python instead of uv, run `pip install docstruct-rag==0.8.0` there and set `DOCSTRUCT_PYTHON` to that Python.

## Use

```js
import { parse } from "docstruct-rag";

const { chunks } = await parse("report.pdf");
console.log(chunks[0].content, chunks[0].section_path, chunks[0].page_num);
```

`parse` takes a path, a file URL or the bytes of a PDF. Choose another output with `format`:

| `format` | Result |
|---|---|
| `"json"` (default) | chunks with their section, pages and metadata |
| `"records"` | chunks with the regions of the page they come from |
| `"structure"` | headings, paragraphs, tables, figures and captions, and how they belong together |
| `"md"`, `"text"` | the whole document as one string |

In `"json"` pages count from 0, in `"records"` and `"structure"` from 1.

Scanned pages need OCR: `await parse("scan.pdf", { ocr: "paddleocr", languages: ["en"] })`.

On the command line:

```bash
npx docstruct-rag run report.pdf --format md --out report.md
```

## Limits

- It starts a Python process for each call, so it does not run in browsers or edge functions.
- Search functions (`rag`, `index`, `query`) are only in the Python package.

Measurements, limits and source: [github.com/CandyButcher27/DocStruct](https://github.com/CandyButcher27/DocStruct). MIT license.
