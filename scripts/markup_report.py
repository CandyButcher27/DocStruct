"""Compare chunker rankings with and without evidence markup (`rescore_markup.py` output).

Documents are the unit of resampling, because questions on one PDF are not independent.

    python scripts/markup_report.py --dir reports/markup --out reports/markup/summary.md
"""

import argparse
import glob
import gzip
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
VARIANTS = ("raw", "gold", "both")
BOOTSTRAP = 2000


def reciprocal_rank(flags):
    return next((1 / (i + 1) for i, f in enumerate(flags) if f), 0.0)


def kendall(a, b):
    """Tau-a over two score lists in the same tool order."""
    pairs = list(itertools.combinations(range(len(a)), 2))
    return sum(np.sign((a[i] - a[j]) * (b[i] - b[j])) for i, j in pairs) / len(pairs)


def load(folder):
    rows, errors, stats = defaultdict(dict), {}, defaultdict(list)
    for path in sorted(glob.glob(f"{folder}/**/*.json.gz", recursive=True)):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            run = json.load(fh)
        for row in run["rows"]:
            rows[run["tool"]][row["id"]] = row
        errors.update({(run["tool"], d): e for d, e in run["errors"].items()})
        stats[run["tool"]] += run["stats"].values()
    return rows, errors, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", default="reports/markup")
    ap.add_argument("--qa", default="data/qa/ohrbench.json")
    ap.add_argument("--out", default="reports/markup/summary.md")
    args = ap.parse_args()

    rows, errors, stats = load(args.dir)
    tools = sorted(rows)
    kind = {r["source_chunk_id"]: r["evidence_source"]
            for r in json.loads((ROOT / args.qa).read_text(encoding="utf-8"))}
    shared = sorted(set.intersection(*(set(rows[t]) for t in tools)))
    doc_of = {q: rows[tools[0]][q]["doc"] for q in shared}
    out = ["# Rankings with and without evidence markup", "",
           f"{len(tools)} chunkers, {len(shared)} questions they all answered, "
           f"{len(set(doc_of.values()))} documents, {len(errors)} failed tool-document pairs.", ""]
    out += [f"- failed: {t} on {d}: {e}" for (t, d), e in sorted(errors.items())]

    rng = np.random.default_rng(0)
    groups = {"all": shared, "table": [q for q in shared if kind[q] == "table"],
              "text": [q for q in shared if kind[q] == "text"]}
    for name, qs in groups.items():
        docs = sorted({doc_of[q] for q in qs})
        at = {d: i for i, d in enumerate(docs)}
        owner = np.array([at[doc_of[q]] for q in qs])
        size = np.bincount(owner, minlength=len(docs))
        draws = rng.integers(0, len(docs), (BOOTSTRAP, len(docs)))
        weight = np.stack([np.bincount(d, minlength=len(docs)) for d in draws])

        def score(key, fn):
            """Mean per tool, and its bootstrap replicates."""
            per_q = np.array([[fn(rows[t][q]["hits"][key]) for q in qs] for t in tools], float)
            per_doc = np.stack([np.bincount(owner, r, minlength=len(docs)) for r in per_q])
            return per_q.mean(1), (weight @ per_doc.T) / (weight @ size)[:, None]

        out += ["", f"## {name}: {len(qs)} questions, {len(docs)} documents", "",
                "MRR (place). `both` strips markup from the evidence and the chunks.", "",
                "| chunker | page | " + " | ".join(f"{r} {v}" for r in ("span", "region")
                                                   for v in VARIANTS) + " |",
                "|---" * 8 + "|"]
        keys = ["page"] + [f"{r}_{v}" for r in ("span", "region") for v in VARIANTS]
        mrr = {k: score(k, reciprocal_rank) for k in keys}
        place = {k: (-mrr[k][0]).argsort().argsort() + 1 for k in keys}
        for i, tool in enumerate(tools):
            out.append(f"| {tool} | " + " | ".join(
                f"{mrr[k][0][i]:.3f} ({place[k][i]})" for k in keys) + " |")
        out.append("")
        for rule in ("span", "region"):
            (a, reps_a), (b, reps_b) = mrr[f"{rule}_raw"], mrr[f"{rule}_both"]
            flips = []
            for i, j in itertools.combinations(range(len(tools)), 2):
                if (a[i] - a[j]) * (b[i] - b[j]) < 0:
                    # How often the documents support the order in each scoring.
                    before = np.mean((reps_a[:, i] - reps_a[:, j]) * (a[i] - a[j]) > 0)
                    after = np.mean((reps_b[:, i] - reps_b[:, j]) * (b[i] - b[j]) > 0)
                    flips.append(f"{tools[i]}/{tools[j]} ({before:.0%} then {after:.0%})")
            taus = [kendall(x, y) for x, y in zip(reps_a, reps_b)]
            lo, hi = np.percentile(taus, [2.5, 97.5])
            out.append(f"- **{rule}**: raw against both, Kendall tau {kendall(a, b):.2f} "
                       f"[{lo:.2f}, {hi:.2f}]; {len(flips)} of "
                       f"{len(tools) * (len(tools) - 1) // 2} pairs swap: {', '.join(flips) or 'none'}")
        page = mrr["page"][0]
        out.append("- tau with the page rule: " + ", ".join(
            f"{k} {kendall(page, mrr[k][0]):.2f}" for k in keys[1:]))

        out += ["", "Found in the top 5, per chunker:", "",
                "| chunker | page | span raw | span both | region raw | region both "
                "| rules disagree raw | both | page only raw | both | wrong page: span both | region both |",
                "|---" * 12 + "|"]
        table = []
        for tool in tools:
            r = [rows[tool][q] for q in qs]
            hit = {k: np.array([any(x["hits"][k]) for x in r]) for k in keys}
            cells = [hit[k].mean() for k in ("page", "span_raw", "span_both", "region_raw", "region_both")]
            for test in (lambda s, g: (hit["page"] != s) | (s != g),
                         lambda s, g: hit["page"] & ~s & ~g):
                cells += [test(hit[f"span_{v}"], hit[f"region_{v}"]).mean() for v in ("raw", "both")]
            for rule in ("span", "region"):
                tried = [f for x in r for f in x["wrong"][f"{rule}_both"]]
                cells.append(np.mean(tried) if tried else 0.0)
            table.append(cells)
            out.append(f"| {tool} | " + " | ".join(f"{c:.1%}" for c in cells) + " |")
        out.append("| **mean** | " + " | ".join(f"{c:.1%}" for c in np.mean(table, 0)) + " |")

    out += ["", "## Chunk sizes", "", "| chunker | chunks | words per chunk |", "|---|---|---|"]
    for tool in tools:
        n = sum(s["chunks"] for s in stats[tool])
        out.append(f"| {tool} | {n} | {sum(s['words'] for s in stats[tool]) / n:.0f} |")
    text = "\n".join(out) + "\n"
    Path(args.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
