"""Score one chunker under every relevance rule, with and without markup stripping.

Retrieval runs once per question (exact cosine + BM25, RRF, as `benchmark_tool` with
``exact=True``), so the variants differ only in how a hit is decided:

    raw   gold and chunk as written
    gold  markup stripped from the gold
    both  markup stripped from gold and chunk (the main result)

The retrieved text is saved with the flags, so nothing has to be rerun to read a case.
Each question is also scored against five random chunks from other pages, which measures
how often a rule fires on text that cannot be the evidence.

`ranked` holds the whole fused pool (20 to 40 chunks) with its flags and word counts, so
`markup_budget.py` can compare tools at equal text length. Every chunk is saved beside the
results, so a new scoring question does not need another chunking run.

    python scripts/rescore_markup.py --tool docstruct --limit-docs 3
"""

import argparse
import gzip
import json
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from docstruct.eval.markup import strip_markup  # noqa: E402
from docstruct.eval.relevance import is_relevant, is_relevant_page, is_relevant_region  # noqa: E402

RULES = {"span": is_relevant, "region": is_relevant_region}


def flags(texts, clean, gold):
    """Per-rank hits for each text rule and variant."""
    bare = strip_markup(gold)
    variants = {"raw": (texts, gold), "gold": (texts, bare), "both": (clean, bare)}
    return {f"{rule}_{name}": [int(fn(t, g)) for t in side]
            for rule, fn in RULES.items() for name, (side, g) in variants.items()}


def score_document(chunks, cases, embedder, top_k):
    import numpy as np
    from rank_bm25 import BM25Okapi

    from docstruct import config
    from docstruct.eval.benchmark import _pages_of, _rrf

    texts = [c.text for c in chunks]
    clean = [strip_markup(t) for t in texts]
    pages = [_pages_of(c) for c in chunks]
    if not any(pages):
        raise RuntimeError("chunks carry no page metadata")
    candidates = max(top_k * 4, config.BM25_CANDIDATES)
    q_prefix, d_prefix = config.EMBEDDING_PREFIXES.get(config.EMBEDDING_MODEL, ("", ""))
    vectors = embedder.encode([d_prefix + t for t in texts], show_progress_bar=False)
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    queries = embedder.encode([q_prefix + c.question for c in cases], show_progress_bar=False)
    bm25 = BM25Okapi([t.lower().split() for t in texts])

    rows, used = [], set()
    for case, qv in zip(cases, queries):
        dense = np.argsort(-(vectors @ qv), kind="stable")[:candidates].tolist()
        scores = bm25.get_scores(case.question.lower().split())
        lexical = sorted(range(len(texts)), key=lambda i: scores[i], reverse=True)[:candidates]
        ranked = _rrf([dense, lexical], k=config.RRF_K)
        top = ranked[:top_k]
        away = [i for i in range(len(texts))
                if pages[i] and min(abs(p - case.page_num) for p in pages[i]) > 1]
        wrong = random.Random(case.question).sample(away, min(5, len(away)))
        deep = flags([texts[i] for i in ranked], [clean[i] for i in ranked], case.answer_span)
        deep["page"] = [int(is_relevant_page(pages[i], case.page_num)) for i in ranked]
        hits = {k: v[:top_k] for k, v in deep.items()}
        rows.append({"doc": case.source_doc, "id": case.source_chunk_id, "question": case.question,
                     "page_num": case.page_num, "top": top, "hits": hits,
                     "ranked": ranked, "ranked_hits": deep,
                     "wrong": flags([texts[i] for i in wrong], [clean[i] for i in wrong],
                                    case.answer_span)})
        used.update(top)
    kept = {i: {"text": texts[i], "pages": pages[i]} for i in sorted(used)}
    every = [{"text": t, "pages": p, "words": len(c.split())} for t, p, c in zip(texts, pages, clean)]
    return rows, kept, every


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tool", required=True)
    ap.add_argument("--pdfs-dir", default="data/ohrbench")
    ap.add_argument("--qa", default="data/qa/ohrbench.json")
    ap.add_argument("--shard", default="0/1", help="i/n: score every n-th document from i")
    ap.add_argument("--limit-docs", type=int, default=0)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--out-dir", default="reports/markup")
    args = ap.parse_args()

    from sentence_transformers import SentenceTransformer

    from docstruct import config
    from docstruct.eval.adapters import get_adapters
    from docstruct.eval.qa_generator import load_qa

    by_doc = {}
    for item in load_qa(args.qa):
        by_doc.setdefault(item.source_doc, []).append(item)
    index, count = map(int, args.shard.split("/"))
    docs = sorted(by_doc)[index::count]
    docs = docs[: args.limit_docs] if args.limit_docs else docs
    adapter = get_adapters([args.tool], cache_dir=None).get(args.tool)
    if adapter is None:
        raise SystemExit(f"adapter unavailable: {args.tool}")
    embedder = SentenceTransformer(config.EMBEDDING_MODEL)

    out = {"tool": args.tool, "shard": args.shard, "top_k": args.top_k,
           "embedder": config.EMBEDDING_MODEL, "rows": [], "chunks": {}, "stats": {}, "errors": {}}
    all_chunks = {}
    for n, doc in enumerate(docs, 1):
        start = time.perf_counter()
        try:
            chunks = [c for c in adapter.chunk(os.path.join(args.pdfs_dir, doc)) if c.text.strip()]
            if not chunks:
                raise RuntimeError("no chunks")
            rows, kept, every = score_document(chunks, by_doc[doc], embedder, args.top_k)
        except Exception as err:  # noqa: BLE001 - one bad PDF must not lose the shard
            out["errors"][doc] = f"{type(err).__name__}: {err}"
            print(f"{n}/{len(docs)} {doc}: ERROR {err}", flush=True)
            continue
        out["rows"] += rows
        out["chunks"][doc] = kept
        out.setdefault("words", {})[doc] = [c["words"] for c in every]
        all_chunks[doc] = every
        out["stats"][doc] = {"chunks": len(chunks), "words": sum(len(c.text.split()) for c in chunks)}
        print(f"{n}/{len(docs)} {doc}: {len(chunks)} chunks, {len(rows)} questions, "
              f"{time.perf_counter() - start:.0f}s", flush=True)

    path = Path(args.out_dir) / f"{args.tool}_{index}.json.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        json.dump(out, fh)
    # .jsonl, so the report scripts' *.json.gz search does not pick it up.
    with gzip.open(path.with_name(f"all_chunks_{args.tool}_{index}.jsonl.gz"), "wt", encoding="utf-8") as fh:
        for doc, every in all_chunks.items():
            fh.write(json.dumps({"doc": doc, "chunks": every}) + "\n")
    print(f"wrote {path}: {len(out['rows'])} questions, {len(out['errors'])} failed documents")
    return 1 if out["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
