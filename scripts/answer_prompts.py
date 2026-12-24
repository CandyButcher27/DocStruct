"""Prompts for FinanceBench questions: docstruct.rag(), the same reranked, plain PyMuPDF text."""

import argparse
import copy
import json
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

RAW = "https://raw.githubusercontent.com/patronus-ai/financebench/main"
URL = f"{RAW}/data/financebench_open_source.jsonl"


def plain(path, name):
    import pymupdf

    import docstruct
    from docstruct.document import Document
    from docstruct.schema import Chunk, SectionPath

    chunks = []
    for n, page in enumerate(pymupdf.open(path)):
        words = page.get_text().split()
        for i in range(0, len(words), 350):
            chunks.append(Chunk(f"p{len(chunks)}", "text", " ".join(words[i:i + 400]),
                                SectionPath(), n, len(chunks), [], {}, n))
    return docstruct.Rag([Document(name, [], chunks, {})])


def build(item):
    import docstruct
    from docstruct.search import _load_reranker

    path, rows = item
    rag = docstruct.rag(path)
    ranked = copy.copy(rag)
    ranked._reranker = _load_reranker()
    arms = {"docstruct": rag, "rerank": ranked, "baseline": plain(path, Path(path).name)}
    print(Path(path).name, {a: len(r._chunks) for a, r in arms.items()}, flush=True)
    return [{"corpus": "financebench", "doc": Path(path).name, "q": r["question"], "gold": r["answer"],
             "type": r["question_type"], "pages": sorted({e["evidence_page_num"] for e in r["evidence"]}),
             **{a: x.prompt(r["question"]) for a, x in arms.items()},
             "found": {a: sorted({p for s in x.search(r["question"]) for p in range(
                 s.chunk.page_num, (s.chunk.page_num if s.chunk.page_end is None else s.chunk.page_end) + 1)})
                 for a, x in arms.items()}} for r in rows]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdfs", required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--of", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in urllib.request.urlopen(URL).read().decode().splitlines()]
    docs = {}
    for r in rows:
        docs.setdefault(str(Path(args.pdfs) / f"{r['doc_name']}.pdf"), []).append(r)
    todo = sorted(docs.items())[args.shard::args.of][:args.limit]
    Path(args.pdfs).mkdir(parents=True, exist_ok=True)
    for path, _ in todo:
        if not Path(path).exists():
            urllib.request.urlretrieve(f"{RAW}/pdfs/{Path(path).name}", path)
    with ProcessPoolExecutor(2) as pool:
        result = [q for part in pool.map(build, todo) for q in part]
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
