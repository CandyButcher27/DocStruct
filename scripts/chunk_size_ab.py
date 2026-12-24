"""Chunk sizes for ``docstruct.rag()``: same blocks, same BM25, same word budget.

``run`` takes one shard of the plan of ``ab.py`` and ``summary`` joins the shards. The last
variant is plain PyMuPDF text in windows of 400 words, the simplest thing a user could do.
"""

import argparse
import collections
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ab  # noqa: E402
import search_ab  # noqa: E402

search_ab.BASELINE = "200/500"


def sizes(low, high, overlap, split=0):
    return {"MIN_CHUNK_TOKENS": low, "MAX_CHUNK_TOKENS": high, "CHUNK_OVERLAP_TOKENS": overlap,
            "SPLIT_BLOCK_WORDS": split}


VARIANTS = {
    "200/500": sizes(200, 500, 75),
    "200/500, split 200": sizes(200, 500, 75, 200),
    "100/350, split 100": sizes(100, 350, 50, 100),
    "100/250": sizes(100, 250, 40),
    "100/250, split 100": sizes(100, 250, 40, 100),
    "50/150, split 50": sizes(50, 150, 25, 50),
}
TITLED = "100/250, split 100, titles searched"
PLAIN = "PyMuPDF, 400 words"


def one(args):
    import pymupdf

    from docstruct import config
    from docstruct.chunking.assembler import build_chunks
    from docstruct.pipeline import run_pipeline

    blocks = run_pipeline(args.pdf).blocks
    page_of = {b.block_id: b.page_num for b in blocks}
    out = {}
    for name, values in VARIANTS.items():
        with config.override(**values):
            out[name] = [{
                "text": c.content,
                "title": " ".join(p for p in (c.section_path.h1, c.section_path.h2, c.section_path.h3) if p),
                "metadata": {"page": c.page_num,
                             "pages": sorted({page_of[b] for b in c.source_block_ids if b in page_of})},
            } for c in build_chunks(blocks) if c.content.strip()]
    out[TITLED] = [{**c, "index": f"{c['title']}\n{c['text']}"} for c in out["100/250, split 100"]]
    out[PLAIN] = []
    for n, page in enumerate(pymupdf.open(args.pdf)):
        words = page.get_text().split()
        out[PLAIN] += [{"text": " ".join(words[i:i + 400]), "metadata": {"page": n, "pages": [n]}}
                       for i in range(0, len(words), 350)]
    ab.write(args.out, out)


def chunk_sets(pdf, timeout):
    with tempfile.TemporaryDirectory() as tmp:
        out = str(Path(tmp) / "chunks.json")
        try:
            subprocess.run([sys.executable, __file__, "one", str(pdf), out], check=True, timeout=timeout,
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        except subprocess.TimeoutExpired:
            return {"error": "timeout"}
        except subprocess.CalledProcessError as exc:
            return {"error": " ".join(exc.stderr.split())[-300:]}
        return ab.read(out)


def run(args):
    from rank_bm25 import BM25Okapi

    plan = ab.read(args.plan)
    docs = [d for d, v in plan["corpora"][args.corpus].items() if v["shard"] == args.shard]
    folder = Path(args.data) / args.corpus
    with ThreadPoolExecutor(ab.WORKERS) as pool:
        parsed = dict(zip(docs, pool.map(
            lambda d: chunk_sets(folder / d, plan["config"]["doc_timeout"]), docs)))
    gold = collections.defaultdict(list)
    for g in ab.read(ab.gold_path(args.corpus)):
        gold[g["source_doc"]].append(g)
    result = {"corpus": args.corpus, "failed": [], "seconds": {}, "chunks": 0, "questions": 0, "rows": {}}
    for doc in docs:
        sets = parsed[doc]
        if sets.get("error") or not all(sets.values()):
            result["failed"].append([doc, sets.get("error") or "0 chunks"])
            continue
        questions = list(dict.fromkeys(g["question"] for g in gold[doc]))
        result["questions"] += len(questions)
        for name, chunks in sets.items():
            result["chunks"] += len(chunks)
            index = BM25Okapi([search_ab.tokens(c.get("index", c["text"])) or [""] for c in chunks])
            ranked = {name: {q: search_ab.order(index.get_scores(search_ab.tokens(q))) for q in questions}}
            scored = search_ab.score(doc, chunks, gold[doc], ranked, ab.modes_of(args.corpus))
            for mode, rows in scored[name].items():
                result["rows"].setdefault(name, {}).setdefault(mode, []).extend(rows)
        print(doc, {n: len(c) for n, c in sets.items()}, flush=True)
    ab.write(args.out, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("one")
    p.add_argument("pdf")
    p.add_argument("out")
    p.set_defaults(fn=one)
    p = sub.add_parser("run")
    p.add_argument("--plan", required=True)
    p.add_argument("--corpus", required=True)
    p.add_argument("--shard", type=int, required=True)
    p.add_argument("--data", default="data")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=run)
    p = sub.add_parser("summary")
    p.add_argument("--shards", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=search_ab.summary)
    args = parser.parse_args()
    args.fn(args)
