"""Compare chunkers at equal text length, before and after markup is stripped.

Reads `rescore_markup.py` output that carries `ranked`. Chunks are read in rank order until
a word budget is used up, with `benchmark.recall_within`: the chunk that crosses the budget
counts for the share that fits. Words are counted after stripping markup, so a tool that
writes `|` and `<br>` does not pay for them, and every variant reads exactly the same text.

    python scripts/markup_budget.py --dir reports/markup --out reports/markup/equal_length.md
"""

import argparse
import glob
import gzip
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from docstruct.eval.benchmark import recall_within  # noqa: E402
from markup_report import BOOTSTRAP, kendall  # noqa: E402

BUDGETS = (500, 1000, 2000)
KEYS = ("page", "span_raw", "span_both", "region_raw", "region_both")


def started(flags, words, budget):
    """True if a hit begins inside the budget, for counting where rules disagree."""
    used = 0
    for hit, n in zip(flags, words):
        if used >= budget:
            return False
        if hit:
            return True
        used += n
    return False


def load(folder):
    rows = defaultdict(dict)
    for path in sorted(glob.glob(f"{folder}/**/*.json.gz", recursive=True)):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            run = json.load(fh)
        for row in run["rows"]:
            size = run["words"][row["doc"]]
            rows[run["tool"]][row["id"]] = {
                "doc": row["doc"], "hits": row["ranked_hits"],
                "words": [max(size[i], 1) for i in row["ranked"]]}
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", default="reports/markup")
    ap.add_argument("--qa", default="data/qa/ohrbench.json")
    ap.add_argument("--out", default="reports/markup/equal_length.md")
    args = ap.parse_args()

    qa = json.loads((ROOT / args.qa).read_text(encoding="utf-8"))
    kind = {r["source_chunk_id"]: r["evidence_source"] for r in qa}
    rows = load(args.dir)
    tools = sorted(rows)
    shared = sorted(set.intersection(*(set(rows[t]) for t in tools)))
    doc_of = {q: rows[tools[0]][q]["doc"] for q in shared}
    pairs = list(itertools.combinations(range(len(tools)), 2))
    out = ["# Chunkers at equal text length", "",
           f"{len(tools)} chunkers, {len(shared)} questions, {len(set(doc_of.values()))} documents. "
           "Share of questions whose evidence is in the first N words retrieved (place). "
           "`both` strips markup from the evidence and the chunks.", "",
           "Questions where the retrieved pool holds fewer words than the budget:", "",
           "| chunker | " + " | ".join(f"{b:,}" for b in BUDGETS) + " |", "|---" * 4 + "|"]
    for t in tools:
        have = np.array([sum(rows[t][q]["words"]) for q in shared])
        out.append(f"| {t} | " + " | ".join(f"{(have < b).mean():.1%}" for b in BUDGETS) + " |")

    rng = np.random.default_rng(0)
    for name in ("all", "table", "text"):
        qs = [q for q in shared if name in ("all", kind[q])]
        docs = sorted({doc_of[q] for q in qs})
        at = {d: i for i, d in enumerate(docs)}
        owner = np.array([at[doc_of[q]] for q in qs])
        size = np.bincount(owner, minlength=len(docs))
        weight = np.stack([np.bincount(d, minlength=len(docs))
                           for d in rng.integers(0, len(docs), (BOOTSTRAP, len(docs)))])
        for budget in BUDGETS:
            mean, reps = {}, {}
            for key in KEYS:
                per_q = np.array([[recall_within(rows[t][q]["hits"][key], rows[t][q]["words"], budget)
                                   for q in qs] for t in tools])
                per_doc = np.stack([np.bincount(owner, r, minlength=len(docs)) for r in per_q])
                mean[key], reps[key] = per_q.mean(1), (weight @ per_doc.T) / (weight @ size)[:, None]
            place = {k: (-mean[k]).argsort().argsort() + 1 for k in KEYS}
            out += ["", f"## {name}, {budget:,} words: {len(qs)} questions, {len(docs)} documents", "",
                    "| chunker | " + " | ".join(KEYS) + " |", "|---" * (len(KEYS) + 1) + "|"]
            out += [f"| {t} | " + " | ".join(f"{mean[k][i]:.3f} ({place[k][i]})" for k in KEYS) + " |"
                    for i, t in enumerate(tools)]
            out.append("")
            for a, b in (("span_raw", "span_both"), ("region_raw", "region_both"),
                         ("page", "span_both"), ("page", "region_both"), ("span_both", "region_both")):
                lo, hi = np.percentile([kendall(x, y) for x, y in zip(reps[a], reps[b])], [2.5, 97.5])
                swaps = [f"{tools[i]}/{tools[j]}" for i, j in pairs
                         if (mean[a][i] - mean[a][j]) * (mean[b][i] - mean[b][j]) < 0]
                out.append(f"- {a} against {b}: Kendall tau {kendall(mean[a], mean[b]):.2f} "
                           f"[{lo:.2f}, {hi:.2f}], {len(swaps)} of {len(pairs)} pairs swap: "
                           f"{', '.join(swaps) or 'none'}")
            for key in ("span_both", "region_both"):
                if "docstruct" not in tools:
                    break
                us, cells = tools.index("docstruct"), []
                for i, t in enumerate(tools):
                    if i != us:
                        lo, hi = np.percentile(reps[key][:, us] - reps[key][:, i], [2.5, 97.5])
                        cells.append(f"{t} {mean[key][us] - mean[key][i]:+.3f} [{lo:+.3f}, {hi:+.3f}]")
                out.append(f"- DocStruct minus each, {key}: " + "; ".join(cells))
            for v in ("raw", "both"):
                gap, only = [], []
                for t in tools:
                    p, s, r = (np.array([started(rows[t][q]["hits"][k], rows[t][q]["words"], budget)
                                         for q in qs]) for k in ("page", f"span_{v}", f"region_{v}"))
                    gap.append(((p != s) | (s != r)).mean())
                    only.append((p & ~s & ~r).mean())
                out.append(f"- {v}: any two rules disagree {np.mean(gap):.1%}, "
                           f"only the page rule says found {np.mean(only):.1%}")
    text = "\n".join(out) + "\n"
    Path(args.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
