"""Before/after benchmark of two DocStruct refs. Driven by .github/workflows/ab.yml.

Edit .github/ab.json (base, candidate; "HEAD" means the pushed commit) and push to a
branch named bench/ab-<name>. Each ref is installed in its own venv and parses every
document once; the harness checkout then scores both sets of chunks identically under
span, region and page. The benchmark builds one index per document, so sharding by
document cannot change a score, and both refs of a document always share a runner.
"corpora" picks a subset of the corpora listed under "shards"; leave it out to run all.

    python scripts/ab.py plan --out plan.json
    python scripts/ab.py run --plan plan.json --corpus ohrbench --shard 0 \
        --base-python A/bin/python --candidate-python B/bin/python --out shard.json
    python scripts/ab.py summary --plan plan.json --shards shards/ --out-dir reports/ab
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REFS = ("base", "candidate")
MODES = ("span", "region", "page")
# Gold that names evidence pages and quotes no text cannot be scored by a text rule.
PAGE_ONLY = {"mmlongbench"}
METRICS = {"hyb_rr": "MRR", "hyb_recall": "Recall@5", "all_evidence": "All-evidence@5",
           "hyb_recall_1000w": "Recall, 1,000 words", "hyb_recall_2000w": "Recall, 2,000 words"}
# Two documents at a time on a 4-vCPU runner: memory for 500-page filings, not CPU, is
# the limit, and fuller machines make the parse times noisier.
WORKERS = 2


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=1), encoding="utf-8")


def gold_path(corpus):
    return ROOT / "data" / "qa" / f"{corpus}.json"


def modes_of(corpus):
    return ("page",) if corpus in PAGE_ONLY else MODES


def page_counts(corpus, docs, data):
    """From the committed manifest when it has them, so planning needs no PDFs."""
    manifest = ROOT / "reports" / f"{corpus}_manifest.json"
    known = {m["file"]: m.get("pages") for m in read(manifest)} if manifest.exists() else {}
    if all(known.get(d) for d in docs):
        return {d: known[d] for d in docs}
    import pypdfium2

    return {d: len(pypdfium2.PdfDocument(Path(data) / corpus / d)) for d in docs}


def assign_shards(pages: dict, n: int) -> dict:
    """Largest document first onto the least-loaded shard. {doc: shard}"""
    load = [0] * n
    out = {}
    for doc in sorted(pages, key=lambda d: (-pages[d], d)):
        shard = load.index(min(load))
        out[doc] = shard
        load[shard] += pages[doc]
    return out


def plan(args):
    cfg = read(args.config)
    corpora = cfg.get("corpora") or list(cfg["shards"])
    unknown = set(corpora) - set(cfg["shards"])
    if unknown:
        raise SystemExit(f"no shard count for {sorted(unknown)} in {args.config}")
    result = {"base": args.base_sha, "candidate": args.candidate_sha, "config": cfg, "corpora": {}}
    matrix = []
    for corpus in corpora:
        docs = sorted({g["source_doc"] for g in read(gold_path(corpus))})
        docs = docs[: cfg["limit"] or None]
        pages = page_counts(corpus, docs, args.data)
        shards = assign_shards(pages, min(cfg["shards"][corpus], len(docs)))
        result["corpora"][corpus] = {d: {"pages": pages[d], "shard": shards[d]} for d in docs}
        matrix += [{"corpus": corpus, "shard": s} for s in sorted(set(shards.values()))]
        print(corpus, len(docs), "docs", sum(pages.values()), "pages", len(set(shards.values())), "shards")
    write(args.out, result)
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as fh:
            fh.write(f"matrix={json.dumps(matrix)}\n")


def shard_docs(args):
    docs = read(args.plan)["corpora"][args.corpus]
    write(args.out, [d for d, v in docs.items() if v["shard"] == args.shard])


def parse_one(args):
    """Runs inside a ref's own venv: only that ref's code and core dependencies."""
    import docstruct.pipeline  # noqa: F401 - import cost is not parse time
    from docstruct.eval.adapters.docstruct_adapter import DocStructAdapter

    if Path(sys.prefix).name == "venv-candidate":  # same code, with the layout model
        docstruct.config.LAYOUT_BACKEND = "heron"
    start = time.perf_counter()
    chunks = DocStructAdapter().chunk(args.pdf)
    write(args.out, {
        "seconds": time.perf_counter() - start,
        "module": docstruct.__file__,
        "chunks": [{"id": c.id, "text": c.text, "metadata": c.metadata} for c in chunks],
    })


def parse(python, pdf, timeout):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "chunks.json")
        start = time.perf_counter()
        try:
            proc = subprocess.run([python, __file__, "one", str(pdf), out], env=env, timeout=timeout,
                                  capture_output=True, text=True, encoding="utf-8", errors="replace")
        except subprocess.TimeoutExpired:
            return {"seconds": timeout, "error": f"timeout after {timeout}s"}
        if proc.returncode:
            tail = " ".join(proc.stderr.split())[-300:]
            return {"seconds": time.perf_counter() - start, "error": f"exit {proc.returncode}: {tail}"}
        result = read(out)
    if not any(c["text"].strip() for c in result["chunks"]):
        result["error"] = "0 chunks"
    return result


class CachedEmbedder:
    """Identical text is embedded once, so equal chunks get bit-equal vectors."""

    def __init__(self, model):
        self.model, self.cache = model, {}

    def encode(self, texts, **kwargs):
        key = tuple(texts)
        if key not in self.cache:
            self.cache[key] = self.model.encode(texts, **kwargs)
        return self.cache[key]


def run(args):
    from sentence_transformers import SentenceTransformer

    from docstruct import config
    from docstruct.eval.adapters.base import ChunkAdapter, EvalChunk
    from docstruct.eval.benchmark import benchmark_tool
    from docstruct.eval.qa_generator import load_qa
    from docstruct.eval.relevance import is_relevant

    plan_ = read(args.plan)
    docs = {d: v["pages"] for d, v in plan_["corpora"][args.corpus].items() if v["shard"] == args.shard}
    order = sorted(docs, key=lambda d: -docs[d])
    pythons = {"base": args.base_python, "candidate": args.candidate_python}
    timeout = plan_["config"]["doc_timeout"]
    pdf_dir = Path(args.data) / args.corpus

    def both(item):
        i, doc = item
        out = {}
        # Alternate which ref goes first, so a warm page cache favours neither.
        for ref in REFS if i % 2 == 0 else REFS[::-1]:
            out[ref] = parse(pythons[ref], pdf_dir / doc, timeout)
            print(f"{doc} ({docs[doc]}p) {ref}: {out[ref]['seconds']:.1f}s "
                  f"{out[ref].get('error') or str(len(out[ref]['chunks'])) + ' chunks'} "
                  f"[{out[ref].get('module', '')}]", flush=True)
        return doc, out

    with ThreadPoolExecutor(WORKERS) as pool:
        parsed = dict(pool.map(both, enumerate(order)))

    class Replay(ChunkAdapter):
        def __init__(self, ref):
            self.name = ref

        def chunk(self, pdf_path):
            return [EvalChunk(**c) for c in parsed[os.path.basename(pdf_path)][self.name]["chunks"]]

    qa = load_qa(str(gold_path(args.corpus)))
    embedder = CachedEmbedder(SentenceTransformer(config.EMBEDDING_MODEL))
    result = {"corpus": args.corpus, "shard": args.shard, "docs": {}, "rows": {}}
    for doc in order:
        result["docs"][doc] = {"pages": docs[doc]}
        for ref in REFS:
            p = parsed[doc][ref]
            info = {"seconds": round(p["seconds"], 2), "error": p.get("error")}
            if not p.get("error"):
                text = json.dumps([[c["text"], c["metadata"]] for c in p["chunks"]])
                info["sha"] = hashlib.sha256(text.encode()).hexdigest()[:16]
            result["docs"][doc][ref] = info
    for ref in REFS:
        pdfs = [str(pdf_dir / d) for d in order if not parsed[d][ref].get("error")]
        result["rows"][ref] = {}
        for mode in modes_of(args.corpus):
            scored = benchmark_tool(Replay(ref), pdfs, qa, embedder, relevance=mode, exact=True)
            if scored.errors:
                raise RuntimeError(f"{ref} {mode}: {scored.errors} documents failed while scoring")
            result["rows"][ref][mode] = scored.per_question
            if mode == "span":
                fate(scored.per_question, {d: parsed[d][ref].get("chunks") for d in docs}, qa, is_relevant, pdf_dir)
                print(ref, collections.Counter(r["fate"] for r in scored.per_question), flush=True)
            for d in scored.per_doc:
                result["docs"][d["doc"]][ref].update(
                    {k: d[k] for k in ("n_chunks", "avg_words_per_chunk", "coverage", "duplication")})
    write(args.out, result)


def fate(rows, chunks_of, qa, relevant, pdf_dir):
    """Why a question fails: found, ranked low, split over chunks, lost by the parser, or no such text in the PDF."""
    import pypdfium2

    from docstruct.eval.relevance import contains_verbatim

    answers = {(q.source_doc, q.source_chunk_id, q.question): q for q in qa}
    for row in rows:
        q = answers[row["doc"], row["source_id"], row["question"]]
        chunks = chunks_of[row["doc"]]
        page = " ".join(c["text"] for c in chunks if int(q.page_num) in c["metadata"]["pages"])
        if row["hyb_recall"]:
            row["fate"] = "found"
        elif any(relevant(c["text"], q.answer_span) for c in chunks):
            row["fate"] = "ranked low"
        elif contains_verbatim(page, q.answer_span) or relevant(page, q.answer_span):
            row["fate"] = "split"
        else:
            pdf = pypdfium2.PdfDocument(pdf_dir / row["doc"])
            n = int(q.page_num)
            raw = pdf[n].get_textpage().get_text_range() if 0 <= n < len(pdf) else ""
            lost = contains_verbatim(raw, q.answer_span) or relevant(raw, q.answer_span)
            row["fate"] = "lost by the parser" if lost else "not in the PDF text"


def collect(plan_, shards, corpus, only=None):
    """Merge shards into per-document info and rows; a failed document scores zero.

    Every planned document is present in the result: one with no shard output is a
    failure on both refs, never a smaller denominator.
    """
    wanted = [d for d in plan_["corpora"][corpus] if only is None or d in only]
    docs = {d: {"pages": plan_["corpora"][corpus][d]["pages"],
                **{r: {"seconds": 0.0, "error": "no result: shard job lost"} for r in REFS}} for d in wanted}
    modes = modes_of(corpus)
    rows = {r: {m: [] for m in modes} for r in REFS}
    for shard in shards:
        if shard["corpus"] != corpus:
            continue
        docs.update({d: v for d, v in shard["docs"].items() if d in docs})
        for ref in REFS:
            for mode in modes:
                rows[ref][mode] += [q for q in shard["rows"][ref][mode] if q["doc"] in docs]
    gold = [g for g in read(gold_path(corpus)) if g["source_doc"] in docs]
    for ref in REFS:
        zeros = [{"doc": g["source_doc"], "question": g["question"], "source_id": g["source_chunk_id"],
                  "page_num": g["page_num"], "hyb_rr": 0.0, "hyb_recall": 0.0, "hyb_recall_1000w": 0.0, "hyb_recall_2000w": 0.0}
                 for g in gold if docs[g["source_doc"]][ref].get("error")]
        for mode in modes:
            rows[ref][mode] = sorted(rows[ref][mode] + zeros, key=lambda q: q["doc"])
            assert len(rows[ref][mode]) == len(gold), (corpus, ref, mode)
    return docs, rows, gold


def mean(xs):
    xs = list(xs)
    return round(statistics.fmean(xs), 4) if xs else None


def evaluate(docs, rows, gold):
    from docstruct.eval.stats import paired_by_question, question_key, question_records

    domain = {(g["source_doc"], g["source_chunk_id"], g["question"]):
              g.get("domain") or g.get("question_type") for g in gold}
    pages = collections.defaultdict(set)
    for g in gold:
        pages[g["source_doc"], g["source_chunk_id"], g["question"]].add(g["page_num"])
    slices = {"all": set(domain)}
    for name in sorted(set(domain.values())):
        slices[name] = {k for k, v in domain.items() if v == name}
    multi = {k for k, v in pages.items() if len(v) > 1}
    slices["evidence on 2+ pages"] = multi
    for name in sorted(set(domain.values())):
        slices[f"{name}, 2+ pages"] = slices[name] & multi

    out = {"metrics": {}, "paired": []}
    for mode in rows["base"]:
        for ref in REFS:
            r, info = rows[ref][mode], [d[ref] for d in docs.values()]
            q = question_records(r)
            out["metrics"][f"{mode}/{ref}"] = {
                "mrr": mean(x["hyb_rr"] for x in r), "recall": mean(x["hyb_recall"] for x in r),
                "all_evidence": mean(x["all_evidence"] for x in q),
                "all_evidence_multipage": mean(x["all_evidence"] for x in q if x["n_pages"] > 1),
                "context_words": round(mean(x["context_words"] for x in r if "context_words" in x) or 0, 1),
                "coverage": mean(d["coverage"] for d in info if "coverage" in d),
                "duplication": mean(d["duplication"] for d in info if "duplication" in d),
                "n_chunks": sum(d.get("n_chunks", 0) for d in info),
                "parse_seconds": round(sum(d["seconds"] for d in info), 1),
                "failed_docs": sum(bool(d["error"]) for d in info),
                "rows": len(r), "questions": len(q),
            }
        for name, keys in slices.items():
            if not keys:
                continue
            side = {ref: [x for x in rows[ref][mode] if question_key(x) in keys] for ref in REFS}
            for metric, label in METRICS.items():
                stat = paired_by_question(side["candidate"], side["base"], metric)
                out["paired"].append({
                    "mode": mode, "slice": name, "metric": label,
                    **{ref: mean(x[metric] for x in question_records(side[ref])) for ref in REFS}, **stat})
    return out


def table(head, body):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head),
            *("| " + " | ".join("-" if c is None else str(c) for c in row) + " |" for row in body), ""]


def paired_table(paired):
    return table(["mode", "slice", "n", "metric", "base", "candidate", "diff", "95% CI", "p", "95% CI by document"],
                 [[p["mode"], p["slice"], p["n"], p["metric"], p["base"], p["candidate"],
                   f"{p['diff']:+.4f}", f"[{p['ci_low']:+.4f}, {p['ci_high']:+.4f}]", p["p_value"],
                   f"[{p['doc_ci_low']:+.4f}, {p['doc_ci_high']:+.4f}]"]
                  for p in paired])


def summary(args):
    plan_ = read(args.plan)
    shards = [read(p) for p in sorted(Path(args.shards).rglob("shard-*.json"))]
    same_ref = plan_["base"] == plan_["candidate"]
    md = ["# DocStruct A/B", "",
          f"base `{plan_['config']['base']}` {plan_['base']}  ",
          f"candidate `{plan_['config']['candidate']}` {plan_['candidate']}", "",
          "Diff is candidate minus base, paired bootstrap over source questions (10,000 resamples). "
          "p-values are not corrected for the number of rows.", ""]
    report = {"plan": plan_, "corpora": {}}
    broken = []
    for corpus in plan_["corpora"]:
        docs, rows, gold = collect(plan_, shards, corpus)
        res = evaluate(docs, rows, gold)
        failures = [{"doc": d, "ref": r, "pages": v["pages"], "error": v[r]["error"]}
                    for d, v in docs.items() for r in REFS if v[r]["error"]]
        changed = [d for d, v in docs.items() if v["base"].get("sha") != v["candidate"].get("sha")]
        ratios = [v["candidate"]["seconds"] / v["base"]["seconds"] for v in docs.values()
                  if not v["base"]["error"] and not v["candidate"]["error"]]
        res.update(docs=docs, rows=rows, failures=failures, changed_docs=changed,
                   median_time_ratio=round(statistics.median(ratios), 3) if ratios else None)
        report["corpora"][corpus] = res

        m = res["metrics"]
        modes = modes_of(corpus)
        first = m[f"{modes[0]}/base"]
        md += [f"## {corpus}", "",
               f"{len(docs)} documents, {sum(d['pages'] for d in docs.values())} pages, "
               f"{first['rows']} evidence rows, {first['questions']} questions. "
               f"Chunks differ on {len(changed)} documents. "
               f"Median per-document parse time, candidate / base: {res['median_time_ratio']}.", "",
               "MRR and Recall@5 are per evidence row (the project's existing metrics). "
               "A failed document scores zero.", ""]
        if modes != MODES:
            md += ["Span and region are not applicable: this gold names pages and quotes no text.", ""]
        md += table(["mode", "ref", "MRR", "Recall@5", "All-evidence@5", "All-evidence@5, 2+ pages",
                     "context words", "coverage", "duplication", "chunks", "parse s", "failed docs"],
                    [[*key.split("/"), *(v[k] for k in ("mrr", "recall", "all_evidence", "all_evidence_multipage",
                      "context_words", "coverage", "duplication", "n_chunks", "parse_seconds", "failed_docs"))]
                     for key, v in m.items()])
        md += ["### Paired difference (each question weighs one)", "", *paired_table(res["paired"])]
        if failures:
            md += ["### Failed documents", "",
                   *table(["doc", "ref", "pages", "error"],
                          [[f["doc"], f["ref"], f["pages"], f["error"].replace("|", "/")] for f in failures])]
            both_ok = set(docs) - {f["doc"] for f in failures}
            if both_ok:
                res["paired_common_docs"] = evaluate(*collect(plan_, shards, corpus, both_ok))["paired"]
                md += [f"### Paired difference on the {len(both_ok)} documents both refs parsed", "",
                       *paired_table(res["paired_common_docs"])]
        slow = sorted(docs, key=lambda d: -max(docs[d][r]["seconds"] for r in REFS))[:10]
        md += ["### Slowest documents", "",
               *table(["doc", "pages", "base s", "candidate s"],
                      [[d, docs[d]["pages"], docs[d]["base"]["seconds"], docs[d]["candidate"]["seconds"]]
                       for d in slow])]
        if same_ref and (changed or rows["base"] != rows["candidate"]):
            broken.append(corpus)
    if same_ref:
        md += [f"**A/A check: {'FAILED on ' + ', '.join(broken) if broken else 'identical chunks and scores'}.**", ""]
    write(Path(args.out_dir) / "summary.json", report)
    Path(args.out_dir, "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    return 1 if broken else 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--config", default=ROOT / ".github" / "ab.json")
    p.add_argument("--base-sha", default="")
    p.add_argument("--candidate-sha", default="")
    p.add_argument("--data", default=ROOT / "data")
    p.add_argument("--out", required=True)
    p = sub.add_parser("docs", help="write one shard's document names, for the fetch scripts")
    p.add_argument("--plan", required=True)
    p.add_argument("--corpus", required=True)
    p.add_argument("--shard", type=int, required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("one")
    p.add_argument("pdf")
    p.add_argument("out")
    p = sub.add_parser("run")
    p.add_argument("--plan", required=True)
    p.add_argument("--corpus", required=True)
    p.add_argument("--shard", type=int, required=True)
    p.add_argument("--base-python", required=True)
    p.add_argument("--candidate-python", required=True)
    p.add_argument("--data", default=ROOT / "data")
    p.add_argument("--out", required=True)
    p = sub.add_parser("summary")
    p.add_argument("--plan", required=True)
    p.add_argument("--shards", required=True)
    p.add_argument("--out-dir", default=ROOT / "reports" / "ab")
    args = ap.parse_args()
    return {"plan": plan, "docs": shard_docs, "one": parse_one, "run": run, "summary": summary}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
