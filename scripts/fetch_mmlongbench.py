"""Fetch MMLongBench-Doc (arXiv:2407.01523) as a page-level, cross-page corpus.

Human-annotated questions over long PDFs, CC-BY-NC-4.0 for the questions. The licence of
the PDFs themselves is not stated: never commit them or upload them as artifacts.

The gold names evidence pages and quotes no text, so only page mode means anything here;
`answer_span` is empty. Left out, before any DocStruct score was computed on this data:
unanswerable questions, questions with no evidence page or one past the end of the file,
documents without text on 80% of their pages, and documents already in OHR-Bench
(compared by content). `domain` says what the evidence is:

    text or table    every source is plain text or a table
    chart or figure  at least one source is a chart or an image; a text chunker can land
                     on the page but cannot hold the answer
    layout           the rest: titles, page counts and other layout facts

    python scripts/fetch_mmlongbench.py                    # rebuild gold (662 MB; needs pyarrow and data/ohrbench)
    python scripts/fetch_mmlongbench.py --docs docs.json   # only download these committed documents
    python scripts/fetch_mmlongbench.py --limit 1          # only download the first committed document
"""

import argparse
import ast
import io
import json
import re
import urllib.parse
from pathlib import Path

from corpus_tools import (
    ROOT, SAME_DOCUMENT, fetch_from_manifest, get, has_text_layer, overlap, page_texts, sha256,
    shingles, write_json,
)

CORPUS = "mmlongbench"
REVISION = "2ff6aa9237fc777b6627dc57a486e9225ac5fb86"
HF = f"https://huggingface.co/datasets/yubo2333/MMLongBench-Doc/resolve/{REVISION}"
PDF_DIR = ROOT / "data" / CORPUS
CACHE = PDF_DIR / "_download"
LICENSE = "QA CC-BY-NC-4.0; PDF licence not stated, do not redistribute"
PLAIN = {"Pure-text (Plain-text)", "Table"}
VISUAL = {"Chart", "Figure"}


def kind_of(sources):
    if VISUAL & set(sources):
        return "chart or figure"
    return "text or table" if sources and set(sources) <= PLAIN else "layout"


def rows_for(doc, questions, n_pages):
    """One gold row per evidence page. Pages are 1-based in the source, 0-based here."""
    out = []
    for i, q in questions:
        pages = sorted(set(ast.literal_eval(q["evidence_pages"])))
        if q["answer"] == "Not answerable" or not pages or not all(1 <= p <= n_pages for p in pages):
            continue
        sources = ast.literal_eval(q["evidence_sources"])
        out += [{"question": q["question"], "answer_span": "", "source_doc": doc,
                 "source_chunk_id": f"mmlongbench_{i:04d}", "page_num": p - 1, "section_path": "",
                 "answer": str(q["answer"]), "evidence_source": " + ".join(sources), "domain": kind_of(sources)}
                for p in pages]
    return out


def flat(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def build():
    import pyarrow.parquet as pq

    known = {p.name: shingles(page_texts(p)) for p in sorted((ROOT / "data" / "ohrbench").glob("*.pdf"))}
    if len(known) < 95:
        raise SystemExit("fetch ohrbench first: it is needed to exclude shared documents")
    by_doc = {}
    table = pq.read_table(io.BytesIO(get(f"{HF}/data/train-00000-of-00001.parquet"))).to_pylist()
    for i, q in enumerate(table):
        by_doc.setdefault(q["doc_id"], []).append((i, q))
    CACHE.mkdir(parents=True, exist_ok=True)
    gold, manifest, skipped = [], [], {}
    for name in sorted(by_doc):
        cached = CACHE / name
        if not cached.exists():
            cached.write_bytes(get(f"{HF}/documents/{urllib.parse.quote(name)}"))
        pages = page_texts(cached)
        mine = shingles(pages)
        rows = rows_for(flat(name), by_doc[name], len(pages))
        twin = next((k for k, v in known.items() if overlap(mine, v) >= SAME_DOCUMENT), None)
        if not has_text_layer(pages):
            skipped[name] = "no text layer"
        elif twin:
            skipped[name] = "in OHR-Bench"
        elif not rows:
            skipped[name] = "no usable question"
        else:
            dest = PDF_DIR / flat(name)
            dest.write_bytes(cached.read_bytes())
            gold += rows
            manifest.append({"file": dest.name, "source_name": name, "pages": len(pages), "sha256": sha256(dest),
                             "source": f"{HF}/documents/{urllib.parse.quote(name)}", "license": LICENSE})
    write_json(ROOT / "data" / "qa" / f"{CORPUS}.json", gold)
    write_json(ROOT / "reports" / f"{CORPUS}_manifest.json", manifest)
    for reason in sorted(set(skipped.values())):
        print(f"skipped, {reason}:", sum(r == reason for r in skipped.values()))
    print(f"{len(manifest)} docs, {sum(m['pages'] for m in manifest)} pages, {len(gold)} rows")
    pages_of = {}
    for g in gold:
        pages_of.setdefault((g["domain"], g["source_chunk_id"]), set()).add(g["page_num"])
    for kind in sorted({k for k, _ in pages_of}):
        n = [len(v) for (k, _), v in pages_of.items() if k == kind]
        print(f"  {kind}: {len(n)} questions, {sum(x > 1 for x in n)} with evidence on 2+ pages")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", help="JSON list of committed documents to download; leaves the gold alone")
    ap.add_argument("--limit", type=int, default=0, help="download only the first N committed documents")
    args = ap.parse_args()
    if not (args.docs or args.limit):
        return build()
    if args.docs:
        docs = json.loads(Path(args.docs).read_text(encoding="utf-8"))
    else:
        docs = [m["file"] for m in json.loads((ROOT / "reports" / f"{CORPUS}_manifest.json").read_text(encoding="utf-8"))][: args.limit]
    fetch_from_manifest(CORPUS, lambda m: get(m["source"]), docs)


if __name__ == "__main__":
    main()
