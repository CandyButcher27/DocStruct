import argparse
import sys
import time
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ab
import search_ab

from docstruct import config, parse
from docstruct.chunking.assembler import build_chunks
from docstruct.document import Document
from docstruct.eval.benchmark import _rrf, metrics_from_flags, recall_within
from docstruct.eval.relevance import get_relevance, is_relevant_strict
from docstruct.eval.stats import _clustered_ci, question_records
from docstruct.schema import Chunk, SectionPath
from docstruct.search import Rag, _load_reranker

SETS = ("200/500", "50/150", "PyMuPDF 400", "blocks 400")
RANKERS = ("harness", "word", "rerank")
METRICS = {"hyb_rr": "MRR@5", "hyb_recall_2000w": "Recall 2000w", "hyb_recall": "Recall@5"}
FATES = ("found", "ranked lower", "split", "not in any chunk", "not in PDF text")
RELATIONS = ("caption_of", "refers_to", "section_of", "metadata.refers_to")


def windows(pages):
    chunks = []
    for page, text in pages.items():
        words = text.split()
        for start in range(0, len(words), 350):
            i = len(chunks)
            chunks.append(Chunk(str(i), "text", " ".join(words[start:start + 400]),
                                SectionPath(), page, i, [], {}))
    return chunks


def chunk_sets(pdf):
    import pymupdf

    doc = parse(pdf)
    with config.override(**config.RAG_CHUNKS):
        small = build_chunks(doc.blocks)
    with pymupdf.open(pdf) as source:
        raw = {i: page.get_text() for i, page in enumerate(source)}
    blocks = defaultdict(list)
    for b in doc._ordered_blocks:
        if b.parts:
            lines = iter((b.text or "").splitlines())
            for part in b.parts:
                blocks[part["page"]].extend(next(lines, "") for _ in range(part["lines"]))
        else:
            blocks[b.page_num].append(b.text or "")
    sets = {
        "200/500": doc.chunks,
        "50/150": small,
        "PyMuPDF 400": windows(raw),
        "blocks 400": windows({p: " ".join(lines) for p, lines in blocks.items()}),
    }
    return doc, {k: [c for c in v if c.content.strip()] for k, v in sets.items()}, "\n".join(raw.values())


def rankings(chunks, queries, encoder, reranker):
    from rank_bm25 import BM25Okapi

    texts = [c.content for c in chunks]
    docs = encoder.encode(texts, show_progress_bar=False)
    docs = docs / np.linalg.norm(docs, axis=1, keepdims=True)
    split = BM25Okapi([search_ab.split_words(t) for t in texts])
    words = Rag([Document("", [], chunks, {})])
    pool = max(20, config.BM25_CANDIDATES)
    out = {}
    for q, vector in queries.items():
        dense = search_ab.order(docs @ vector)
        lexical = search_ab.order(split.get_scores(search_ab.split_words(q)))
        harness = _rrf([dense[:pool], lexical[:pool]])[:20]
        word = _rrf([dense[:50], list(words._rank(q))[:50]])[:50]
        scores = reranker.predict([(q, texts[i]) for i in word], show_progress_bar=False)
        out[q] = {"harness": harness, "word": word, "rerank": [word[i] for i in search_ab.order(scores)]}
    return out


def graph(doc, chunks):
    owners = defaultdict(set)
    ids = {}
    edges = {kind: defaultdict(set) for kind in RELATIONS}
    for i, c in enumerate(chunks):
        ids[c.chunk_id] = i
        for block in c.source_block_ids:
            owners[block].add(i)
    for r in doc.structure()["relations"]:
        if r["type"] in edges:
            links = edges[r["type"]]
            for i in owners[r["from"]]:
                for j in owners[r["to"]]:
                    links[i].add(j)
                    links[j].add(i)
    links = edges["metadata.refers_to"]
    for i, c in enumerate(chunks):
        for target in c.metadata.get("refers_to", {}).values():
            if target in ids:
                j = ids[target]
                links[i].add(j)
                links[j].add(i)
    return edges


def link_check(edges, top, count, missed):
    reached = {kind: set().union(*(links[i] for i in top)) - set(top) for kind, links in edges.items()}
    reached["any"] = set().union(*reached.values())
    nearby = sorted(set(range(count)) - set(top),
                    key=lambda i: min((abs(i - j), rank, i) for rank, j in enumerate(top)))
    result = {}
    for kind, linked in reached.items():
        adjacent = set(nearby[:len(linked)])
        result[kind] = {"reached": len(linked), "misses": len(missed),
                        "linked": [row for row, hits in missed.items() if hits & linked],
                        "adjacent": [row for row, hits in missed.items() if hits & adjacent]}
    return result


def absence(texts, span, raw):
    if any(is_relevant_strict(a + " " + b, span) for a, b in pairwise(texts)):
        return "split"
    return "not in any chunk" if is_relevant_strict(raw, span) else "not in PDF text"


def score(doc, corpus, name, chunks, ranked, gold, raw):
    texts = [c.content for c in chunks]
    lengths = [len(t.split()) for t in texts]
    block_pages = {b.block_id: b.page_num for b in doc.blocks}
    pages = [{block_pages[b] for b in c.source_block_ids if b in block_pages} or {c.page_num}
             for c in chunks]
    edges = graph(doc, chunks) if name == "200/500" and corpus != "tatdqa" else None
    records = []
    for (source, question), evidence in gold.items():
        orders = ranked[question]
        candidates = set().union(*orders.values())
        misses = {}
        rows = {r: defaultdict(list) for r in RANKERS}
        fates = {r: {} for r in RANKERS}
        for row_id, g in evidence:
            span = g["answer_span"]
            strict = {i for i, t in enumerate(texts) if is_relevant_strict(t, span)}
            miss = "ranked lower" if strict else absence(texts, span, raw)
            if strict and strict.isdisjoint(orders["word"][:5]):
                misses[row_id] = strict
            for mode in (*ab.modes_of(corpus), "strict"):
                hits = strict
                if mode != "strict":
                    relevant = get_relevance(mode)
                    keys, target = (pages, g["page_num"]) if mode == "page" else (texts, span)
                    hits = {i for i in candidates if relevant(keys[i], target)}
                for ranker, order in orders.items():
                    flags = [i in hits for i in order]
                    rr, _, recall, _ = metrics_from_flags(flags[:5])
                    within = recall_within(flags, [lengths[i] for i in order], 2000)
                    rows[ranker][mode].append({"doc": doc.path, "question": question, "source_id": source,
                                               "hyb_rr": rr, "hyb_recall": recall, "hyb_recall_2000w": within})
                    if mode == "strict":
                        fates[ranker][row_id] = "found" if recall else miss
        record = {"id": evidence[0][0], "cells": {}}
        for ranker in RANKERS:
            metrics = {}
            for mode, group in rows[ranker].items():
                q = question_records(group)[0]
                metrics[mode] = {k: q[k] for k in METRICS}
            record["cells"][ranker] = {"metrics": metrics, "fates": fates[ranker]}
        if edges is not None:
            record["links"] = link_check(edges, orders["word"][:5], len(texts), misses)
        records.append(record)
    return records


def evaluate(pdf, corpus, gold, encoder, reranker):
    doc, sets, raw = chunk_sets(pdf)
    if not gold or not all(sets.values()):
        raise ValueError("empty document or gold")
    questions = dict.fromkeys(q for _, q in gold)
    queries = {q: encoder.encode([q], show_progress_bar=False)[0] for q in questions}
    result = {}
    for name, chunks in sets.items():
        ranked = rankings(chunks, queries, encoder, reranker)
        result[name] = score(doc, corpus, name, chunks, ranked, gold, raw)
    return result


def run(args):
    from sentence_transformers import SentenceTransformer

    plan = ab.read(args.plan)
    gold = defaultdict(lambda: defaultdict(list))
    for i, g in enumerate(ab.read(ab.gold_path(args.corpus))):
        gold[g["source_doc"]][g["source_chunk_id"], g["question"]].append((i, g))
    result = {"corpus": args.corpus, "failed": {}, "docs": {}}
    encoder = SentenceTransformer(config.EMBEDDING_MODEL)
    reranker = _load_reranker()
    for doc, info in plan["corpora"][args.corpus].items():
        if info["shard"] != args.shard:
            continue
        start = time.perf_counter()
        try:
            pdf = Path(args.data) / args.corpus / doc
            result["docs"][doc] = evaluate(pdf, args.corpus, gold[doc], encoder, reranker)
        except Exception as exc:
            result["failed"][doc] = type(exc).__name__
        print(doc, result["failed"].get(doc, "ok"), round(time.perf_counter() - start, 2), "s", flush=True)
        pending = Path(args.out).with_suffix(".tmp")
        ab.write(pending, result)
        pending.replace(args.out)


def tables(corpus, docs):
    lines = []
    for label, held in (("tune", False), ("held-out", True)):
        selected = {d: sets for d, sets in docs.items() if search_ab.held_out(d) == held}
        if not selected:
            continue
        clusters = [d for d, sets in selected.items() for _ in sets["200/500"]]
        lines += [f"## {corpus}, {label} ({len(selected)} documents, {len(clusters)} questions)", ""]
        cells = {(name, ranker): [q["cells"][ranker] for sets in selected.values() for q in sets[name]]
                 for name in SETS for ranker in RANKERS}
        for mode in (*ab.modes_of(corpus), "strict"):
            body = []
            for metric, title in METRICS.items():
                values = {key: np.array([c["metrics"][mode][metric] for c in rows])
                          for key, rows in cells.items()}
                for name in SETS:
                    row = [title, name]
                    for ranker in RANKERS:
                        x = values[name, ranker]
                        delta = x - values["200/500", "harness"]
                        lo, hi = _clustered_ci(delta, clusters)
                        row.append(f"{x.mean():.3f} ({delta.mean():+.3f} [{lo:+.3f}, {hi:+.3f}])")
                    body.append(row)
            lines += [f"### {mode}", "", *ab.table(["Metric", "Chunks", *RANKERS], body)]
        body = []
        for key, rows in cells.items():
            counts = Counter(f for c in rows for f in c["fates"].values())
            body.append([*key, *(counts[f] for f in FATES)])
        lines += ["### Strict evidence rows", "", *ab.table(["Chunks", "Ranker", *FATES], body)]
        if corpus != "tatdqa":
            body = []
            for kind in (*RELATIONS, "any"):
                checks = [q["links"][kind] for sets in selected.values() for q in sets["200/500"]]
                body.append([kind, sum(c["misses"] for c in checks), sum(c["reached"] for c in checks),
                             sum(len(c["linked"]) for c in checks), sum(len(c["adjacent"]) for c in checks)])
            lines += ["### One hop from the word top five, 200/500", "",
                      *ab.table(["Relation", "Ranked lower", "Extra chunks", "Linked hits", "Adjacent hits"], body)]
    return lines


def complete(corpus, sets):
    if not sets.get("200/500"):
        return False
    modes = {*ab.modes_of(corpus), "strict"}
    ids = [q["id"] for q in sets["200/500"]]
    for name in SETS:
        if [q["id"] for q in sets.get(name, [])] != ids:
            return False
        for q in sets[name]:
            if name == "200/500" and corpus != "tatdqa" and not q.get("links"):
                return False
            if set(q["cells"]) != set(RANKERS):
                return False
            for cell in q["cells"].values():
                if not cell.get("fates") or set(cell["metrics"]) != modes:
                    return False
                if any(scores.keys() != METRICS.keys() for scores in cell["metrics"].values()):
                    return False
    return True


def summary(args):
    folder = Path(args.shards)
    plan = Path(args.plan) if args.plan else next(folder.rglob("plan.json"), None)
    docs = defaultdict(dict)
    failed = {}
    for path in sorted(folder.rglob("grid-*.json")):
        shard = ab.read(path)
        corpus = shard["corpus"]
        failed.update({(corpus, d): reason for d, reason in shard["failed"].items()})
        for doc, sets in shard["docs"].items():
            if not complete(corpus, sets):
                failed[corpus, doc] = "incomplete grid"
            else:
                docs[corpus][doc] = sets
    if plan:
        for corpus, wanted in ab.read(plan)["corpora"].items():
            for doc in wanted.keys() - docs[corpus].keys():
                failed.setdefault((corpus, doc), "missing shard")
    lines = [f"# Failed documents ({len(failed)})", ""]
    for (corpus, doc), reason in sorted(failed.items()):
        docs[corpus].pop(doc, None)
        lines.append(f"- {corpus} / {doc} ({reason})")
    lines += ["", "Each question weighs one. Parentheses show the difference from 200/500 harness "
              "and its paired 95% bootstrap interval by document.", ""]
    for corpus, by_doc in docs.items():
        lines += tables(corpus, by_doc)
    report = "\n".join(lines)
    print(report)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    Path(args.out, "grid.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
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
    p.add_argument("--plan")
    p.add_argument("--shards", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=summary)
    args = parser.parse_args()
    args.fn(args)
