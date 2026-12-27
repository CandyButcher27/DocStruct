"""The library-facing surface: :func:`parse` and the :class:`Document` it returns.

``run_pipeline`` returns the pipeline's own result object — blocks, chunks and
diagnostics — which is the right shape for evaluating the pipeline and the
wrong shape for using it. This module is the thin layer in between::

    import docstruct

    doc = docstruct.parse("paper.pdf")
    doc.text                      # whole document, in reading order
    doc.markdown                  # headers, tables and captions preserved
    for chunk in doc.chunks:      # retrieval-ready, section-path annotated
        print(chunk.section_path, chunk.content)

Nothing here is new behaviour; it is the existing pipeline behind names that read
like a text-extraction library rather than like its internals.
"""

from __future__ import annotations

import hashlib
import html
import json
import os
import re
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

from docstruct.chunking.hierarchy_builder import assign_header_levels
from docstruct.extraction.table_extractor import table_to_markdown
from docstruct.utils.geometry import turn_back
from docstruct.schema import Block, BoundingBox, Chunk, SectionPath

_MD_ESCAPE_RE = re.compile(r"([#|*_`])")


def table_to_html(rows, spans=None, header_rows=None) -> str:
    attrs = {}
    covered = set()
    for span in spans or ():
        r, c = span["row"], span["column"]
        down, across = span["rows"], span["columns"]
        attrs[r, c] = (f' rowspan="{down}"' if down > 1 else "") + (
            f' colspan="{across}"' if across > 1 else ""
        )
        covered.update(
            (i, j) for i in range(r, r + down) for j in range(c, c + across) if (i, j) != (r, c)
        )
    out = ["<table>"]
    for r, row in enumerate(rows):
        tag = "th" if r < (header_rows or 0) else "td"
        out.append("<tr>")
        for c, value in enumerate(row):
            if (r, c) not in covered:
                out.append(f"<{tag}{attrs.get((r, c), '')}>{html.escape(str(value or ''))}</{tag}>")
        out.append("</tr>")
    return "".join(out) + "</table>"


def _escape_md(text: str) -> str:
    """Escape Markdown control characters in body text so they render literally."""
    return _MD_ESCAPE_RE.sub(r"\\\1", text)


def refuse_overwrite(out: Union[str, Path], *inputs: Union[str, Path]) -> None:
    """Raise if ``out`` is one of ``inputs``, however its path is spelled."""
    for src in inputs:
        if os.path.exists(out) and os.path.exists(src) and os.path.samefile(out, src):
            raise shutil.SameFileError(f"{out} is the input PDF; choose another output path")


class Document:
    """A parsed PDF: its blocks, its chunks, and views over them."""

    def __init__(self, path: str, blocks: List[Block], chunks: List[Chunk], diagnostics: Dict):
        self.path = path
        self._abs_path = os.path.abspath(path)  # still the input after a chdir
        self.blocks = blocks
        self.chunks = chunks
        self.diagnostics = diagnostics
        self._outline_levels = {}

    def __repr__(self) -> str:
        return (
            f"Document({self.path!r}, pages={self.diagnostics.get('pages')}, "
            f"blocks={len(self.blocks)}, chunks={len(self.chunks)})"
        )

    def __iter__(self) -> Iterator[Chunk]:
        return iter(self.chunks)

    def __len__(self) -> int:
        return len(self.chunks)

    def _write(self, path: Union[str, Path], payload: str) -> None:
        refuse_overwrite(path, self.path, self._abs_path)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(payload)

    # --- text views ------------------------------------------------------

    @property
    def _ordered_blocks(self) -> List[Block]:
        """What there is to read, in order: every block but running headers and footers."""
        return sorted(
            (b for b in self.blocks if b.label != "furniture"), key=lambda b: b.reading_order
        )

    @property
    def text(self) -> str:
        """Plain text of the whole document in reading order."""
        return "\n\n".join(
            b.text.strip() for b in self._ordered_blocks if (b.text or "").strip()
        )

    @property
    def markdown(self) -> str:
        """Markdown with heading levels, tables and captions preserved.

        Rendered from blocks rather than chunks: chunks are sized for retrieval and
        deliberately merge across headings, which is the wrong shape for a document
        you intend to read.
        """
        levels = assign_header_levels(self.blocks) | self._outline_levels
        parts: List[str] = []
        for block in self._ordered_blocks:
            if block.label == "figure":
                bb = block.bbox
                parts.append(
                    f"![figure](page={block.page_num} "
                    f"bbox={bb.x0:.0f},{bb.y0:.0f},{bb.x1:.0f},{bb.y1:.0f})"
                )
                continue
            body = (block.text or "").strip()
            if not body:
                continue
            if block.label == "header":
                parts.append("#" * levels.get(block.block_id, 3) + " " + _escape_md(body))
            elif block.label == "caption":
                parts.append(f"*{_escape_md(body)}*")
            elif block.label == "table":
                parts.append(table_to_markdown(block.table_data) if block.table_data else _escape_md(body))
            else:
                parts.append(_escape_md(body))
        return "\n\n".join(parts)

    def to_markdown(self, path: Optional[str] = None) -> str:
        """Return :attr:`markdown`, optionally writing it to ``path``."""
        md = self.markdown
        if path:
            self._write(path, md)
        return md

    @property
    def tables(self) -> List[Tuple[Optional[List[List[str]]], int, SectionPath]]:
        """``(grid, page_num, section_path)`` for every table chunk."""
        by_id = {b.block_id: b for b in self.blocks}
        out = []
        for chunk in self.chunks_of_type("table"):
            block = by_id.get(chunk.source_block_ids[0]) if chunk.source_block_ids else None
            out.append((block.table_data if block else None, chunk.page_num, chunk.section_path))
        return out

    @property
    def tables_html(self) -> List[str]:
        return [
            table_to_html(b.table_data, b.table_spans, b.header_rows)
            for b in self._ordered_blocks if b.table_data
        ]

    @property
    def figures(self) -> List[Tuple[int, BoundingBox]]:
        """``(page_num, bbox)`` for every detected figure block, in reading order."""
        return [(b.page_num, b.bbox) for b in self._ordered_blocks if b.label == "figure"]

    def pages(self) -> Dict[int, str]:
        """Plain text per page number, in reading order within each page."""
        out: Dict[int, List[str]] = {}
        for block in self._ordered_blocks:
            body = (block.text or "").strip()
            if body:
                out.setdefault(block.page_num, []).append(body)
        return {page: "\n\n".join(bodies) for page, bodies in sorted(out.items())}

    # --- chunk views -----------------------------------------------------

    def chunks_of_type(self, chunk_type: str) -> List[Chunk]:
        """Chunks of one kind: ``text``, ``table``, ``figure_caption``, ``abstract``."""
        return [c for c in self.chunks if c.chunk_type == chunk_type]

    @property
    def fields(self) -> List[Dict]:
        """Form entries, each with name, value, page and bbox: the fields of a fillable
        form, or the "label: value" pairs of a page laid out as a form."""
        return [{**f, "page": f["page"] + 1} for f in self.diagnostics.get("fields") or []]

    def records(self) -> List[Dict]:
        """The chunks as plain dictionaries, each with the places it was read from.

        Pages count from 1 here, as a reader counts them. ``source_regions`` are boxes in
        points from the top left corner of the page.
        """
        by_id = {b.block_id: b for b in self.blocks}
        ocr = self.diagnostics.get("ocr") or {}
        out = []
        for chunk in self.chunks:
            path = chunk.section_path
            last = chunk.page_num if chunk.page_end is None else chunk.page_end
            regions = []
            for block in (by_id[i] for i in chunk.source_block_ids if i in by_id):
                box = block.bbox
                parts = block.parts or [
                    {"page": block.page_num, "bbox": [box.x0, box.y0, box.x1, box.y1]}
                ]
                for part in parts:
                    if not chunk.page_num <= part["page"] <= last:
                        continue
                    skew = ocr.get(str(part["page"]), {}).get("skew", 0.0)
                    regions.append({
                        "page": part["page"] + 1,
                        "bbox": [round(v, 1) for v in turn_back(part["bbox"], skew, box)],
                        "type": block.label,
                    })
            entries = {
                f["name"]: f["value"] for f in self.fields if f["name"] and any(
                    r["page"] == f["page"]
                    and r["bbox"][0] <= f["bbox"][2] and f["bbox"][0] <= r["bbox"][2]
                    and r["bbox"][1] - 1 <= (f["bbox"][1] + f["bbox"][3]) / 2 <= r["bbox"][3] + 1
                    for r in regions
                )
            }
            read = [
                ocr[str(n)]["confidence"] for n in range(chunk.page_num, last + 1)
                if ocr.get(str(n), {}).get("confidence") is not None
            ]
            metadata = {k: v for k, v in chunk.metadata.items() if k not in ("h1", "h2", "h3")}
            if read:
                metadata["ocr_confidence"] = round(sum(read) / len(read), 4)
            out.append({
                "id": chunk.chunk_id,
                "text": chunk.content,
                "type": chunk.chunk_type,
                "section": [name for name in (path.h1, path.h2, path.h3) if name],
                "page_start": chunk.page_num + 1,
                "page_end": last + 1,
                "metadata": {"source": self.path, **metadata, **({"fields": entries} if entries else {})},
                "source_regions": regions,
            })
        return out

    def sections(self) -> List[str]:
        """Distinct section paths present, in first-appearance order."""
        seen: List[str] = []
        for chunk in self.chunks:
            path = " > ".join(
                p for p in (chunk.section_path.h1, chunk.section_path.h2, chunk.section_path.h3) if p
            )
            if path and path not in seen:
                seen.append(path)
        return seen

    # --- serialization ---------------------------------------------------

    def to_dict(self) -> Dict:
        return {
            "path": self.path,
            "diagnostics": self.diagnostics,
            "chunks": [asdict(c) for c in self.chunks],
        }

    def to_json(self, path: Optional[str] = None, *, indent: int = 2) -> str:
        payload = json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)
        if path:
            self._write(path, payload)
        return payload

    def structure(self) -> Dict:
        """The elements of the document and the relations between them, as a plain dict."""
        from docstruct.structure import build_structure

        return build_structure(self)

    def to_structure_json(self, path: Optional[str] = None) -> str:
        """Return :meth:`structure` as JSON, optionally writing it to ``path``."""
        payload = json.dumps(self.structure(), indent=2, ensure_ascii=False)
        if path:
            self._write(path, payload)
        return payload

    def to_jsonl(self, path: Optional[str] = None) -> str:
        """One chunk per line -- the shape most vector-store ingest scripts expect."""
        lines = []
        for export_id, c in zip(self._export_ids(), self.chunks):
            lines.append(json.dumps({
                "id": export_id,
                "text": c.content,
                "metadata": self._metadata(c),
            }, ensure_ascii=False))
        payload = chr(10).join(lines)
        if path:
            self._write(path, payload + chr(10))
        return payload

    def _export_ids(self) -> List[str]:
        """Chunk ids that stay unique when several documents share one store.

        ``chunk_id`` restarts at ``chunk_0000`` in every document, so it is prefixed
        with a digest of the path and the chunk text. Text alone would collide for two
        copies of one file; path alone for two uploads with the same name.
        """
        key = json.dumps([self.path, [c.content for c in self.chunks]])
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
        return [f"{digest}:{c.chunk_id}" for c in self.chunks]

    def _metadata(self, chunk: Chunk) -> Dict:
        """Flat, JSON-safe metadata: vector stores reject nested values and ``None``,
        so section levels that are not set are left out."""
        sp = chunk.section_path
        meta = {
            "source": self.path,
            "chunk_type": chunk.chunk_type,
            "page": chunk.page_num,
            "page_end": chunk.page_end,
            "reading_order": chunk.reading_order,
            "section_h1": sp.h1,
            "section_h2": sp.h2,
            "section_h3": sp.h3,
            "section_path": " > ".join(x for x in (sp.h1, sp.h2, sp.h3) if x),
        }
        return {key: value for key, value in meta.items() if value is not None}

    # --- framework hand-off ----------------------------------------------

    def to_langchain(self) -> List:
        """Convert to ``langchain_core.documents.Document`` objects.

        The section path travels in metadata, which is the whole point: a LangChain
        retriever can then filter or display "which section did this come from",
        which a fixed-size splitter cannot tell it.
        """
        try:
            from langchain_core.documents import Document as LCDocument
        except ImportError as err:  # pragma: no cover - depends on user env
            raise ImportError(
                "to_langchain() needs langchain-core: pip install langchain-core"
            ) from err
        return [LCDocument(id=export_id, page_content=c.content, metadata=self._metadata(c))
                for export_id, c in zip(self._export_ids(), self.chunks)]

    def to_llamaindex(self) -> List:
        """Convert to LlamaIndex ``TextNode`` objects, section path in metadata."""
        try:
            from llama_index.core.schema import TextNode
        except ImportError as err:  # pragma: no cover - depends on user env
            raise ImportError(
                "to_llamaindex() needs llama-index-core: pip install llama-index-core"
            ) from err
        return [TextNode(text=c.content, id_=export_id, metadata=self._metadata(c))
                for export_id, c in zip(self._export_ids(), self.chunks)]

    def stats(self) -> Dict:
        """Counts a caller needs before indexing: how many chunks, how much text,
        and how much of the document's own words survived into them."""
        words = [len(c.content.split()) for c in self.chunks]
        by_type: Dict[str, int] = {}
        for c in self.chunks:
            by_type[c.chunk_type] = by_type.get(c.chunk_type, 0) + 1
        return {
            "path": self.path,
            "n_blocks": len(self.blocks),
            "n_chunks": len(self.chunks),
            "n_pages": self.diagnostics.get("pages", len({b.page_num for b in self.blocks})),
            "chunk_words_total": sum(words),
            "chunk_words_mean": round(sum(words) / len(words), 1) if words else 0.0,
            "chunk_words_min": min(words) if words else 0,
            "chunk_words_max": max(words) if words else 0,
            "chunks_by_type": by_type,
            "n_sections": len(self.sections()),
        }


def parse(
    pdf_path: Union[str, Path],
    *,
    extraction_backend: Union[str, Callable, None] = None,
    layout: Union[str, Callable, None] = None,
    languages: Optional[Sequence[str]] = None,
    cache_dir: Optional[str] = None,
    password: Optional[str] = None,
    config: Optional[Dict[str, object]] = None,
    on_page: Optional[Callable[[int, int], None]] = None,
) -> Document:
    """Parse a PDF into a :class:`Document`.

    ``extraction_backend`` reads pages, and pictures in pages, that hold no digital text:
    ``"paddleocr"``, ``"tesseract"`` or a function (see :mod:`docstruct.ocr`). Pages with
    digital text never go through it. ``languages`` are the codes of the languages to
    expect there, such as ``("hi", "en")``.

    ``cache_dir`` caches detector output and populated blocks by PDF content hash,
    so re-parsing an unchanged file is close to free. ``password`` unlocks an
    encrypted PDF, and turns the cache off for this call. ``config`` is a mapping of
    ``config.py`` overrides applied only for this call (no global mutation, so other
    threads never see them), e.g.
    ``parse("x.pdf", config={"MIN_CHUNK_TOKENS": 300})``.
    """
    from docstruct.pipeline import run_pipeline

    config = dict(config or {})
    if layout is not None:
        config["LAYOUT_BACKEND"] = layout
    if extraction_backend is not None:
        config["EXTRACTION_BACKEND"] = extraction_backend
    if languages is not None:
        config["OCR_LANGUAGES"] = (languages,) if isinstance(languages, str) else tuple(languages)

    pdf_path = str(pdf_path)
    result = run_pipeline(
        pdf_path, cache_dir=cache_dir, password=password,
        config=config, on_page=on_page,
    )
    document = Document(pdf_path, result.blocks, result.chunks, result.diagnostics)
    document._outline_levels = result.outline_levels
    return document


def parse_bytes(
    data: bytes,
    *,
    name: str = "<bytes>",
    **kwargs,
) -> Document:
    """Parse a PDF held in memory.

    A web service receiving an upload has bytes, not a path, and writing them to a
    temp file only to have the parser read them back is a round trip through the
    filesystem for nothing. pdfplumber opens file-like objects, but
    the pipeline is path-oriented throughout (the content-hash cache keys on the file), so this writes one temp file and cleans it up.
    That is honest about the current design rather than pretending to be zero-copy.

    ``name`` is what appears as ``Document.path``; give it the original filename so
    diagnostics and chunk ids stay meaningful.
    """
    import os
    import tempfile

    from docstruct.errors import DocStructError, InvalidPDFError

    # Readers accept leading bytes before the header as long as it is in the first 1 KB.
    if b"%PDF" not in data[:1024]:
        raise InvalidPDFError(f"{name}: not a PDF (no %PDF header)")

    fd, tmp = tempfile.mkstemp(suffix=".pdf")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        doc = parse(tmp, **kwargs)
        doc.path = name
        return doc
    except DocStructError as err:
        raise type(err)(str(err).replace(tmp, name)) from err.__cause__
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def parse_many(
    pdf_paths,
    *,
    workers: Optional[int] = None,
    on_error: str = "raise",
    **kwargs,
):
    """Parse several PDFs across processes, yielding ``(path, Document | Exception)``.

    Processes rather than threads: parsing is CPU-bound in pdfplumber, so threads would
    serialise on the GIL.

    ``on_error="raise"`` propagates the first failure; ``on_error="return"`` yields the
    exception in place of the Document, which is what a batch job over a real corpus
    wants -- one malformed PDF in 500 should not lose the other 499.

    Results arrive in completion order, not input order. Sort by path if you need
    determinism across the *batch*; determinism of each document's chunks is
    guaranteed either way.

    Options are pickled to the workers, so ``on_page`` must be a module-level function
    here, not a lambda; it runs in the worker process. Call this from a script only under
    ``if __name__ == "__main__":``, because each worker imports the script.
    """
    import concurrent.futures as cf
    import multiprocessing

    from docstruct import config as _config

    # Not the Linux default, fork: a worker forked while another thread holds a lock can
    # hang for ever, and the pool then never shuts down.
    spawn = multiprocessing.get_context("spawn")

    # Worker processes do not inherit a surrounding config.override().
    if overrides := {**_config.active_overrides(), **(kwargs.get("config") or {})}:
        kwargs["config"] = overrides

    paths = [str(p) for p in pdf_paths]
    if on_error not in ("raise", "return"):
        raise ValueError("on_error must be 'raise' or 'return'")

    def results():
        with cf.ProcessPoolExecutor(max_workers=workers, mp_context=spawn) as ex:
            futures = {ex.submit(parse, p, **kwargs): p for p in paths}
            try:
                for fut in cf.as_completed(futures):
                    path = futures[fut]
                    try:
                        yield path, fut.result()
                    except Exception as err:  # noqa: BLE001
                        if on_error == "raise":
                            raise
                        yield path, err
            finally:
                # On an error, or when the caller stops iterating, drop the queued work;
                # leaving the `with` block would otherwise run all of it first.
                ex.shutdown(wait=False, cancel_futures=True)

    # A nested generator, so bad arguments raise here and not at the first next().
    return results()
