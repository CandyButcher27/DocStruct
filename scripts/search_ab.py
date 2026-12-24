"""Which search should ship by default? Same chunks, different rankers.

Driven by .github/workflows/search.yml: push to a branch named bench/search-<name>.
The plan and the parsing come from scripts/ab.py. Documents are split in two by a hash of
their name: choose on "tune", report on "held-out".

    python scripts/search_ab.py run --plan plan.json --corpus uda --shard 0 --out shard.json
    python scripts/search_ab.py summary --shards shards/ --out reports/search
"""

from __future__ import annotations

import argparse
import collections
import re
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ab  # noqa: E402

BASELINE = "hybrid-minilm"
POOL = 20
STOP = set("a an and are as at be by did do does for from how in is it its of on or that the "
           "this to was were what when where which who why will with".split())
METRICS = {"hyb_recall": "Recall@5", "all_evidence": "All evidence@5",
           "hyb_recall_1000w": "Recall, 1,000 words", "hyb_recall_2000w": "Recall, 2,000 words"}


def split_words(text):
    return text.lower().split()


def tokens(text):
    """Words without punctuation or a plural s. Numbers keep their inner , and . marks."""
    found = re.findall(r"\d[\d,.]*\d|\w+", text.lower())
    return [t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t
            for t in found if t not in STOP]


def order(scores):
    return [int(i) for i in np.argsort(-np.asarray(scores), kind="stable")]


def models():
    from fastembed import TextEmbedding
    from model2vec import StaticModel
    from sentence_transformers import CrossEncoder, SentenceTransformer

    minilm = SentenceTransformer("all-MiniLM-L6-v2")
    potion = StaticModel.from_pretrained("minishlab/potion-retrieval-32M")
    bge = TextEmbedding("BAAI/bge-small-en-v1.5")
    prefix = "Represent this sentence for searching relevant passages: "
    encoders = {
        "minilm": (lambda t: minilm.encode(t, show_progress_bar=False),) * 2,
        "potion": (potion.encode,) * 2,
        "bge": (lambda t: np.array(list(bge.embed(t, batch_size=16))),
                lambda t: np.array(list(bge.embed([prefix + x for x in t])))),
    }
    return encoders, CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2", max_length=512)


def rankings(texts, questions, encoders, reranker, seconds):
    """{ranker: {question: chunk order}}"""
    from rank_bm25 import BM25Okapi

    from docstruct.eval.benchmark import _rrf

    out = collections.defaultdict(dict)

    def timed(name, fn):
        start = time.perf_counter()
        value = fn()
        seconds[name] += time.perf_counter() - start
        return value

    lexical = {"bm25-split": split_words, "bm25": tokens}
    for name, words in lexical.items():
        index = timed(name, lambda: BM25Okapi([words(t) or [""] for t in texts]))
        for q in questions:
            out[name][q] = timed(name, lambda: order(index.get_scores(words(q))))
    for name, (doc_side, query_side) in encoders.items():
        docs = timed(name, lambda: np.asarray(doc_side(texts), dtype=float))
        docs /= np.linalg.norm(docs, axis=1, keepdims=True) + 1e-12
        queries = timed(name, lambda: np.asarray(query_side(questions), dtype=float))
        for q, vector in zip(questions, queries):
            out[name][q] = order(docs @ vector)
    for q in questions:
        def fuse(*names):
            return _rrf([out[n][q][:POOL] for n in names])

        out[BASELINE][q] = fuse("minilm", "bm25-split")
        for name in encoders:
            out[f"{name}+bm25"][q] = fuse(name, "bm25")
        for first in ("bm25", "minilm+bm25", "potion+bm25"):
            pool = out[first][q][:POOL]
            scores = timed("rerank", lambda: reranker.predict([(q, texts[i]) for i in pool],
                                                              show_progress_bar=False))
            out[f"{first}, reranked"][q] = [pool[i] for i in order(scores)]
    return out


def score(doc, chunks, gold, ranked, modes):
    from docstruct.eval.benchmark import WORD_BUDGETS, recall_within
    from docstruct.eval.relevance import get_relevance

    texts = [c["text"] for c in chunks]
    pages = [c["metadata"].get("pages") or [c["metadata"]["page"]] for c in chunks]
    lengths = [len(t.split()) for t in texts]
    rows = collections.defaultdict(lambda: collections.defaultdict(list))
    for mode in modes:
        relevant = get_relevance(mode)
        keys = pages if mode == "page" else texts
        for g in gold:
            target = g["page_num"] if mode == "page" else g["answer_span"]
            hits = [bool(relevant(k, target)) for k in keys]
            for name, by_question in ranked.items():
                ids = by_question[g["question"]]
                flags = [hits[i] for i in ids]
                row = {"doc": doc, "question": g["question"], "source_id": g["source_chunk_id"],
                       "page_num": g["page_num"], "hyb_recall": float(any(flags[:5]))}
                for budget in WORD_BUDGETS:
                    row[f"hyb_recall_{budget}w"] = recall_within(flags, [lengths[i] for i in ids], budget)
                rows[name][mode].append(row)
    return rows


def run(args):
    plan = ab.read(args.plan)
    docs = [d for d, v in plan["corpora"][args.corpus].items() if v["shard"] == args.shard]
    folder = Path(args.data) / args.corpus
    with ThreadPoolExecutor(ab.WORKERS) as pool:
        parsed = dict(zip(docs, pool.map(
            lambda d: ab.parse(sys.executable, folder / d, plan["config"]["doc_timeout"]), docs)))
    encoders, reranker = models()
    result = {"corpus": args.corpus, "failed": [], "seconds": collections.Counter(), "chunks": 0,
              "questions": 0, "rows": {}}
    gold = collections.defaultdict(list)
    for g in ab.read(ab.gold_path(args.corpus)):
        gold[g["source_doc"]].append(g)
    for doc in docs:
        if parsed[doc].get("error"):
            result["failed"].append([doc, parsed[doc]["error"]])
            continue
        chunks = [c for c in parsed[doc]["chunks"] if c["text"].strip()]
        questions = list(dict.fromkeys(g["question"] for g in gold[doc]))
        ranked = rankings([c["text"] for c in chunks], questions, encoders, reranker, result["seconds"])
        result["chunks"] += len(chunks)
        result["questions"] += len(questions)
        for name, by_mode in score(doc, chunks, gold[doc], ranked, ab.modes_of(args.corpus)).items():
            for mode, rows in by_mode.items():
                result["rows"].setdefault(name, {}).setdefault(mode, []).extend(rows)
        print(doc, len(chunks), "chunks", len(questions), "questions", flush=True)
    ab.write(args.out, result)


def held_out(doc):
    return zlib.crc32(doc.encode()) % 2 == 1


def summary(args):
    from docstruct.eval.stats import paired_by_question, question_records

    shards = [ab.read(p) for p in sorted(Path(args.shards).rglob("search-*.json"))]
    rows = collections.defaultdict(list)
    seconds, totals, failed = collections.Counter(), collections.Counter(), []
    for s in shards:
        seconds.update(s["seconds"])
        totals.update(chunks=s["chunks"], questions=s["questions"])
        failed += [[s["corpus"], *f] for f in s["failed"]]
        for name, by_mode in s["rows"].items():
            for mode, r in by_mode.items():
                rows[s["corpus"], mode, name] += r
    names = list(dict.fromkeys(name for _, _, name in rows))
    lines = [f"# Search methods on the same chunks\n\n{len(shards)} shards, {totals['questions']} questions, "
             f"{totals['chunks']} chunks. * = 95% interval by document against {BASELINE} excludes zero."]
    lines += [f"- failed: {f}" for f in failed]
    records = []
    for corpus, mode in dict.fromkeys((c, m) for c, m, _ in rows):
        for half, keep in (("tune", lambda d: not held_out(d)), ("held-out", held_out)):
            for pages in ("all", "2+ pages"):
                body = []
                for name in names:
                    def pick(who):
                        got = [r for r in rows[corpus, mode, who] if keep(r["doc"])]
                        if pages == "all":
                            return got
                        many = {(q["doc"], q["source_id"], q["question"])
                                for q in question_records(got) if q["n_pages"] > 1}
                        return [r for r in got if (r["doc"], str(r["source_id"]), r["question"]) in many]

                    mine, base = pick(name), pick(BASELINE)
                    questions = question_records(mine)
                    if len(questions) < 20:
                        continue
                    cells = [name]
                    for metric in METRICS:
                        value = sum(q[metric] for q in questions) / len(questions)
                        d = paired_by_question(mine, base, metric)
                        clear = d["doc_ci_low"] * d["doc_ci_high"] > 0
                        records.append({"corpus": corpus, "mode": mode, "half": half, "pages": pages,
                                        "ranker": name, "metric": metric, "n": len(questions),
                                        "value": round(value, 4), **d})
                        cells.append(f"{value:.3f} ({d['diff']:+.3f}{'*' if clear else ''})")
                    body.append("| " + " | ".join(cells) + " |")
                if body:
                    lines += [f"\n## {corpus}, {mode}, {half}, {pages} (n={len(questions)})\n",
                              "| search | " + " | ".join(METRICS.values()) + " |",
                              "|---" * (len(METRICS) + 1) + "|", *body]
    lines += ["\n## Seconds in total on the runner\n", *[f"- {k}: {v:.0f}" for k, v in seconds.most_common()]]
    ab.write(Path(args.out) / "search.json", {"records": records, "seconds": seconds, "failed": failed})
    (Path(args.out) / "search.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(required=True)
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
    p.set_defaults(fn=summary)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
