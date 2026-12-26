"""Command-line interface for DocStruct."""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from pathlib import Path
from typing import List, Optional, Sequence

from docstruct.document import refuse_overwrite
from docstruct.errors import DocStructError
from docstruct.ocr import BACKENDS
from docstruct.pipeline import run_pipeline


_DEFAULT_DB = "./chroma"


def _fail(message) -> int:
    print("error: " + " ".join(str(message).split()), file=sys.stderr)
    return 1


def _section_label(section) -> str:
    parts = [p for p in (section.h1, section.h2, section.h3) if p]
    return " > ".join(parts) if parts else "(root)"


def _ocr_options(args) -> dict:
    return {
        "extraction_backend": args.extraction_backend,
        "layout": args.layout,
        "languages": args.languages.split(",") if args.languages else None,
    }


def _add_ocr_options(parser) -> None:
    parser.add_argument("--layout", choices=["heron"], help="let this layout model find headings, captions and page furniture")
    parser.add_argument("--extraction-backend", default=None, choices=sorted(BACKENDS),
                        help="read scanned pages and pictures of text with this OCR engine")
    parser.add_argument("--languages", default=None, help="comma list for OCR, e.g. hi,en")


def _cmd_run(args) -> int:
    import docstruct

    # Back-compat: --json is an alias for --format json --out <path>.
    out, fmt = args.out, args.format
    if args.json:
        out, fmt = args.json, "json"
    if out:
        refuse_overwrite(out, args.pdf)

    doc = docstruct.parse(args.pdf, cache_dir=args.cache_dir, **_ocr_options(args))
    diag = doc.diagnostics
    print(
        f"pages={diag['pages']} blocks={diag['n_blocks']} "
        f"chunks={diag['n_chunks']}"
    )
    for chunk in doc.chunks[: args.limit]:
        preview = chunk.content.replace("\n", " ")
        if len(preview) > 90:
            preview = preview[:90] + "..."
        print(f"  [{chunk.chunk_type}] {_section_label(chunk.section_path)} "
              f"(p{chunk.page_num + 1}): {preview}")

    if out:
        if fmt == "md":
            payload = doc.to_markdown()
        elif fmt == "text":
            payload = doc.text
        elif fmt == "structure":
            payload = doc.to_structure_json()
        else:
            payload = json.dumps(doc.records(), indent=2, ensure_ascii=False) if fmt == "records" else doc.to_json()
        with open(out, "w", encoding="utf-8") as fh:
            fh.write(payload)
        print(f"wrote {fmt} -> {out}")
    return 0


def _expand_pdfs(paths: Sequence[str]) -> List[str]:
    """Replace each folder by the PDFs in it and its subfolders."""
    pdfs: List[str] = []
    for path in paths:
        if os.path.isdir(path):
            found = sorted(str(p) for p in Path(path).rglob("*")
                           if p.suffix.lower() == ".pdf" and p.is_file())
            if not found:
                raise FileNotFoundError(f"{path}: no PDF files in this folder")
            pdfs += found
        else:
            pdfs.append(path)
    return pdfs


def _cmd_index(args) -> int:
    import docstruct
    from docstruct.indexing.vector_store import VectorStore

    pdfs = _expand_pdfs(args.pdfs)
    if os.path.exists(args.db) and not os.path.isdir(args.db):
        raise NotADirectoryError(f"{args.db}: --db must be a folder")
    store = VectorStore(persist_dir=args.db)
    status = 0
    for pdf in pdfs:
        try:
            result = docstruct.parse(pdf, cache_dir=args.cache_dir, **_ocr_options(args))
        except (DocStructError, OSError) as e:
            status = _fail(e)
            continue
        # The full path, so two files called report.pdf stay two documents.
        n = store.index(result.chunks, doc_id=os.path.realpath(pdf))
        print(f"indexed {n} chunks from {pdf}")
    print(f"collection now holds {store.count()} chunks")
    return status


def _cmd_query(args) -> int:
    from docstruct.indexing.vector_store import VectorStore
    from docstruct.query.retriever import Retriever

    if not os.path.isdir(args.db):
        raise FileNotFoundError(f"{args.db}: no index here; run `docstruct index` first")
    where = {"h1": args.h1} if args.h1 else None
    retriever = Retriever(
        VectorStore(persist_dir=args.db), hybrid=args.hybrid, rerank_model=args.rerank_model
    )
    results = retriever.retrieve(args.text, top_k=args.top_k, where=where)
    if not results:
        print("no results")
        return 0
    for r in results:
        preview = r.content.replace("\n", " ")
        if len(preview) > 120:
            preview = preview[:120] + "..."
        print(f"{r.citation()}\n  {preview}\n")
    return 0


def _cmd_visualize(args) -> int:
    from docstruct.visualize import render_annotated

    refuse_overwrite(args.out, args.pdf)
    result = run_pipeline(args.pdf, cache_dir=args.cache_dir)
    out = render_annotated(args.pdf, result.blocks, args.out)
    print(f"wrote annotated PDF -> {out}")
    return 0


def _cmd_export_annotations(args) -> int:
    from docstruct.eval.annotate import export_annotation_session

    refuse_overwrite(args.out, args.pdf)
    out, n_boxes, n_pages = export_annotation_session(
        args.pdf, args.out, dpi=args.dpi
    )
    print(f"wrote draft session -> {out} ({n_boxes} boxes, {n_pages} pages)")
    print("Open tools/annotate.html in a browser, load this file, correct the "
          "boxes, and download the ground-truth JSON to data/annotations/.")
    return 0


def _cmd_gen_qa(args) -> int:
    from docstruct.llm.client import LLMClient
    from docstruct.eval.qa_generator import generate_for_pdf, save_qa, load_qa

    if args.pace is not None:
        from docstruct import config as _config

        _config.QA_REQUEST_PACING_SECONDS = args.pace

    kwargs = {"provider": args.provider}
    if args.model:
        kwargs["model"] = args.model
    client = LLMClient(**kwargs)
    print(f"generating Q&A with '{args.provider}' model '{client.model}' ...", flush=True)

    # Resume: keep questions already saved, skip documents already done.
    all_items = load_qa(args.out) if os.path.exists(args.out) else []
    done = {it.source_doc for it in all_items}
    if done:
        print(f"resuming: {len(all_items)} items for {len(done)} docs already on disk", flush=True)

    for pdf in args.pdfs:
        if os.path.basename(pdf) in done:
            print(f"  {pdf}: skip (already done)", flush=True)
            continue
        items = generate_for_pdf(pdf, client, n=args.per_doc,
                                 cache_dir=args.cache_dir, max_chars=args.max_chars)
        all_items.extend(items)
        save_qa(all_items, args.out)  # incremental: survive interruptions
        print(f"  {pdf}: {len(items)} questions (total {len(all_items)})", flush=True)

    print(f"wrote {len(all_items)} Q&A items -> {args.out}", flush=True)
    return 0


def _cmd_benchmark(args) -> int:
    import glob as _glob

    from docstruct.eval.adapters import get_adapters, _ALL
    from docstruct.eval.benchmark import run_benchmark
    from docstruct.eval.qa_generator import load_qa
    from docstruct.eval.report import config_snapshot, now_iso, write_report

    qa = load_qa(args.qa)
    pdfs = sorted(_glob.glob(os.path.join(args.pdfs_dir, "*.pdf")))
    names = args.tools.split(",") if args.tools else None
    adapters = get_adapters(names, cache_dir=args.cache_dir)
    skipped = [n for n in (names or _ALL) if n not in adapters]
    print(f"tools: {list(adapters)}  skipped: {skipped}")

    results = run_benchmark(adapters, pdfs, qa, top_k=args.top_k, cache_dir=args.cache_dir,
                            rrf_k=args.rrf_k, reranker_model=args.rerank_model,
                            reference=args.reference, relevance=args.relevance,
                            dump_scores=args.dump_scores)
    meta = {
        "timestamp": now_iso(),
        "n_docs": len({q.source_doc for q in qa}),
        "n_questions": len(qa),
        "llm_model": args.model or "gpt-oss:120b",
        "skipped": skipped,
        "rerank_model": args.rerank_model,
        "reference": args.reference,
        "relevance": args.relevance,
        "dump_scores": args.dump_scores,
        "config": config_snapshot(),
    }
    # A new name by default, so a run never replaces an earlier report unasked.
    stems = (os.path.join("reports", f"benchmark_{n}") for n in itertools.count(1))
    stem = next(s for s in stems if not (os.path.exists(s + ".md") or os.path.exists(s + ".json")))
    report_md = args.report_md or stem + ".md"
    report_json = args.report_json or stem + ".json"
    os.makedirs(os.path.dirname(os.path.abspath(report_json)), exist_ok=True)
    write_report(results, meta, report_md, report_json)
    print(f"\nwrote report -> {report_md} and {report_json}")
    for i, r in enumerate(results, 1):
        print(f"  {i}. {r.name:14} MRR={r.mrr}  NDCG={r.ndcg}  Recall={r.recall}  Hit@1={r.hit1}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="docstruct",
        description="Local, deterministic, structure-aware PDF chunking for RAG.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run the pipeline on a PDF and print chunks")
    run_p.add_argument("pdf", help="path to a PDF")
    run_p.add_argument("--cache-dir", default=None, help="cache detector proposals here")
    run_p.add_argument("--json", default=None, help="(deprecated) alias for --format json --out")
    run_p.add_argument("--format", choices=("json", "md", "text", "records", "structure"), default="json",
                       help="output format for --out; records: chunks with their source regions; "
                            "structure: elements and the relations between them")
    _add_ocr_options(run_p)
    run_p.add_argument("--out", default=None, help="write converted output to this file")
    run_p.add_argument("--limit", type=int, default=15, help="chunks to preview")
    run_p.set_defaults(func=_cmd_run)

    idx_p = sub.add_parser("index", help="Index one or more PDFs into a vector store")
    idx_p.add_argument("pdfs", nargs="+", help="PDF files, or folders searched for PDFs")
    idx_p.add_argument("--db", default=_DEFAULT_DB, help="index folder (default: %(default)s)")
    idx_p.add_argument("--cache-dir", default=None)
    _add_ocr_options(idx_p)
    idx_p.set_defaults(func=_cmd_index)

    q_p = sub.add_parser("query", help="Query an indexed vector store")
    q_p.add_argument("text", help="query string")
    q_p.add_argument("--db", default=_DEFAULT_DB, help="index folder (default: %(default)s)")
    q_p.add_argument("--top-k", type=int, default=5)
    q_p.add_argument("--h1", default=None, help="filter to a top-level section")
    q_p.add_argument("--hybrid", action="store_true", help="dense + BM25 fused by RRF")
    q_p.add_argument("--rerank-model", default=None,
                     help="cross-encoder to rerank candidates (e.g. cross-encoder/ms-marco-MiniLM-L-6-v2)")
    q_p.set_defaults(func=_cmd_query)

    v_p = sub.add_parser("visualize", help="Render an annotated PDF of detected blocks")
    v_p.add_argument("pdf", help="path to a born-digital PDF")
    v_p.add_argument("--out", required=True, help="output annotated PDF path")
    v_p.add_argument("--cache-dir", default=None)
    v_p.set_defaults(func=_cmd_visualize)

    e_p = sub.add_parser(
        "export-annotations",
        help="Export a pre-filled annotation session for tools/annotate.html",
    )
    e_p.add_argument("pdf", help="path to a born-digital PDF")
    e_p.add_argument("--out", required=True, help="session JSON output path")
    e_p.add_argument("--dpi", type=int, default=110, help="page render DPI for the UI")
    e_p.set_defaults(func=_cmd_export_annotations)

    g_p = sub.add_parser("gen-qa", help="Generate LLM Q&A gold for benchmarking")
    g_p.add_argument("pdfs", nargs="+", help="PDF paths")
    g_p.add_argument("--out", required=True, help="output Q&A JSON path")
    g_p.add_argument("--per-doc", type=int, default=5, help="questions per document")
    g_p.add_argument("--model", default=None, help="LLM model id (default gpt-oss:120b)")
    g_p.add_argument("--provider", default="ollama", choices=("ollama", "groq", "openai"),
                     help="OpenAI-compatible provider to generate gold with")
    # Both of these exist because the right value is a property of the provider's
    # rate limits, not of DocStruct. A generous endpoint should see the whole
    # document in one request; a metered one has to be fed in paced slices.
    g_p.add_argument("--max-chars", type=int, default=None,
                     help="source characters per request (default: config value)")
    g_p.add_argument("--pace", type=float, default=None,
                     help="seconds to wait before each request (0 to disable)")
    g_p.add_argument("--cache-dir", default=None, help="cache detector proposals (reused by benchmark)")
    g_p.set_defaults(func=_cmd_gen_qa)

    b_p = sub.add_parser("benchmark", help="Run the cross-tool retrieval benchmark")
    b_p.add_argument("--pdfs-dir", required=True, help="directory of PDFs")
    b_p.add_argument("--qa", required=True, help="Q&A JSON from gen-qa")
    b_p.add_argument("--report-md", default=None,
                     help="default: a new reports/benchmark_<n>.md")
    b_p.add_argument("--report-json", default=None,
                     help="default: a new reports/benchmark_<n>.json")
    b_p.add_argument("--tools", default=None, help="comma list (default: all available)")
    b_p.add_argument("--top-k", type=int, default=5)
    b_p.add_argument("--model", default=None, help="LLM model id used (recorded in report)")
    b_p.add_argument("--cache-dir", default=None, help="reuse cached detector proposals from gen-qa")
    b_p.add_argument("--rrf-k", type=int, default=60, help="RRF k constant (default 60; lower weights top results more)")
    b_p.add_argument("--rerank-model", default=None, help="cross-encoder model for reranking (e.g. cross-encoder/ms-marco-MiniLM-L-6-v2)")
    b_p.add_argument("--relevance", default="span", choices=["span", "region", "page"],
                     help="span: gold marks a verbatim sentence (our generated corpora). "
                          "region: gold marks the surrounding block (FinanceBench). "
                          "page: gold is written against a normalised parse, so only the "
                          "evidence page id is trustworthy (OHR-Bench).")
    b_p.add_argument("--dump-scores", action="store_true",
                     help="record the continuous relevance score behind each retrieved "
                          "chunk, so the mode's threshold can be swept offline with "
                          "scripts/sweep_relevance_threshold.py instead of a second run. "
                          "No effect under --relevance page, which has no threshold.")
    b_p.add_argument("--reference", default="docstruct",
                     help="tool every other is paired-bootstrap tested against")
    b_p.set_defaults(func=_cmd_benchmark)

    return parser


_EXTRA_FOR_MODULE = {
    "chromadb": "retrieval",
    "sentence_transformers": "retrieval",
    "rank_bm25": "retrieval",
    "fitz": "viz",
    "pymupdf": "viz",
}


def main(argv: Optional[Sequence[str]] = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except ModuleNotFoundError as e:
        extra = _EXTRA_FOR_MODULE.get((e.name or "").split(".")[0])
        if extra is None:
            raise
        print(
            f'error: `docstruct {args.command}` needs {e.name}: pip install "docstruct-rag[{extra}]"',
            file=sys.stderr,
        )
        return 1
    except (DocStructError, OSError) as e:
        return _fail(e)


if __name__ == "__main__":
    sys.exit(main())
