"""How far does each scoring choice reorder the same chunkers, on two benchmarks? Free.

Reads the `rescore_markup.py` runs of OHR-Bench and FinanceBench and keeps the chunkers both
have. One choice changes at a time: markup, the metric, the amount of text, the rule. For each
it gives Kendall tau between the two orders, and the pairs that clearly reverse: one chunker
ahead under the first setting and behind under the second, each with a 95% interval that
excludes zero. Documents are drawn again for the intervals. "noise" is the tau between an order
and the same order on redrawn documents, so what a choice has to beat.

    python scripts/compare_benchmarks.py --ohr runs/ohr --finance runs/finance --out out.md
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from docstruct.eval.benchmark import recall_within  # noqa: E402
from markup_budget import load  # noqa: E402
from markup_report import BOOTSTRAP, kendall  # noqa: E402

TOP = 5
RULES = ("page", "span_both", "region_both")
#           name, setting before, setting after; a setting is (rule, metric)
CHOICES = [
    ("markup, span", ("span_raw", "2000"), ("span_both", "2000")),
    ("markup, region", ("region_raw", "2000"), ("region_both", "2000")),
    ("metric, span", ("span_both", "mrr"), ("span_both", "top5")),
    ("length 500, span", ("span_both", "top5"), ("span_both", "500")),
    ("length 2000, span", ("span_both", "top5"), ("span_both", "2000")),
    ("length 500, page", ("page", "top5"), ("page", "500")),
    ("length 2000, page", ("page", "top5"), ("page", "2000")),
    ("length 500, region", ("region_both", "top5"), ("region_both", "500")),
    ("length 2000, region", ("region_both", "top5"), ("region_both", "2000")),
    ("rule page/span", ("page", "2000"), ("span_both", "2000")),
    ("rule page/region", ("page", "2000"), ("region_both", "2000")),
    ("rule span/region", ("span_both", "2000"), ("region_both", "2000")),
]


def value(row, rule, metric):
    hits = row["hits"][rule]
    if metric == "top5":
        return float(any(hits[:TOP]))
    if metric == "mrr":
        return next((1 / (i + 1) for i, h in enumerate(hits[:TOP]) if h), 0.0)
    return recall_within(hits, row["words"], int(metric))


def reversals(mean_a, reps_a, mean_b, reps_b, tools):
    """Pairs whose order clearly differs, and all pairs whose order differs."""
    clear, swaps = [], 0
    for i, j in itertools.combinations(range(len(tools)), 2):
        a, b = mean_a[i] - mean_a[j], mean_b[i] - mean_b[j]
        if a * b >= 0:
            continue
        swaps += 1
        if a < 0:
            i, j = j, i
        low = np.percentile(reps_a[:, i] - reps_a[:, j], 2.5)
        high = np.percentile(reps_b[:, i] - reps_b[:, j], 97.5)
        if low > 0 and high < 0:
            clear.append(f"{tools[i]}>{tools[j]}")
    return clear, swaps


def report(name, rows, tools, kind):
    shared = sorted(set.intersection(*(set(rows[t]) for t in tools)))
    out = []
    for group in ("all", "table", "text"):
        qs = [q for q in shared if group in ("all", kind[q])]
        docs = sorted({rows[tools[0]][q]["doc"] for q in qs})
        at = {d: i for i, d in enumerate(docs)}
        owner = np.array([at[rows[tools[0]][q]["doc"]] for q in qs])
        size = np.bincount(owner, minlength=len(docs))
        rng = np.random.default_rng(0)
        weight = np.stack([np.bincount(d, minlength=len(docs))
                           for d in rng.integers(0, len(docs), (BOOTSTRAP, len(docs)))])
        cache = {}

        def get(setting):
            if setting not in cache:
                per_q = np.array([[value(rows[t][q], *setting) for q in qs] for t in tools])
                per_doc = np.stack([np.bincount(owner, r, minlength=len(docs)) for r in per_q])
                cache[setting] = per_q.mean(1), (weight @ per_doc.T) / (weight @ size)[:, None]
            return cache[setting]

        out += [f"## {name}, {group}: {len(qs)} questions, {len(docs)} documents", ""]
        if group == "all":
            metrics = ("mrr", "top5", "500", "2000")
            out += ["| chunker | words in top 5 | " + " | ".join(
                f"{r.split('_')[0]} {m}" for r in RULES for m in metrics) + " |",
                "|---" * (2 + len(RULES) * len(metrics)) + "|"]
            for i, t in enumerate(tools):
                words = np.median([sum(rows[t][q]["words"][:TOP]) for q in qs])
                cells = []
                for r in RULES:
                    for m in metrics:
                        mean = get((r, m))[0]
                        cells.append(f"{mean[i]:.3f} ({int((mean > mean[i]).sum()) + 1})")
                out.append(f"| {t} | {words:.0f} | " + " | ".join(cells) + " |")
            out.append("")
        out += ["| choice | tau | noise | swaps | clear reversals |", "|---|---|---|---|---|"]
        for label, a, b in CHOICES:
            (ma, ra), (mb, rb) = get(a), get(b)
            lo, hi = np.percentile([kendall(x, y) for x, y in zip(ra, rb)], [2.5, 97.5])
            noise = np.mean([kendall(ma, x) for x in ra])
            clear, swaps = reversals(ma, ra, mb, rb, tools)
            out.append(f"| {label} | {kendall(ma, mb):.2f} [{lo:.2f}, {hi:.2f}] | {noise:.2f} | "
                       f"{swaps} | {len(clear)} {' '.join(clear)} |")
        out.append("")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ohr", required=True)
    ap.add_argument("--finance", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sets = [("OHR-Bench", load(args.ohr), "ohrbench"),
            ("FinanceBench", load(args.finance), "financebench_items")]
    tools = sorted(set(sets[0][1]) & set(sets[1][1]))
    out = [f"# Scoring choices on two benchmarks: {len(tools)} chunkers", ""]
    for name, rows, qa in sets:
        items = json.loads((ROOT / f"data/qa/{qa}.json").read_text(encoding="utf-8"))
        out += report(name, rows, tools, {r["source_chunk_id"]: r["evidence_source"] for r in items})
    text = "\n".join(out) + "\n"
    Path(args.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
