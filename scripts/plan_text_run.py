"""How many text questions would show which rule ranks the chunkers as their answers do? Free.

Correct answers are simulated from the small test (Stage 78): each case is right with the
share measured for its outcome on text questions. Each simulation draws the documents again.
The spread is what a real run of that size can be expected to show, if those shares hold.

    python scripts/plan_text_run.py --dir runs
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import answer_test  # noqa: E402

RIGHT = {"all": 0.94, "page_only": 0.34, "page_and_one": 0.58, "text_only": 0.32, "none": 0.18}
RULES = ("page", "span", "region")
SIMS = 1000


def tau(a, b):
    i, j = np.triu_indices(len(a), 1)
    return float(np.mean(np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])))


def simulate(found, prob, docs, size, rng):
    """Kendall tau of each rule with simulated answers, one row per simulation."""
    n, names = prob.shape[1], np.unique(docs)
    at = [np.flatnonzero(docs == d) for d in names]
    asked = rng.permutation(n)[:size]
    keep = np.zeros(n, bool)
    keep[asked] = True
    at = [x[keep[x]] for x in at]
    out = []
    for _ in range(SIMS):
        q = np.concatenate([at[i] for i in rng.integers(0, len(at), len(at))])
        # Half of the luck belongs to the question, as hard questions are hard for every chunker.
        shared = rng.random(len(q)) < 0.5
        luck = np.where(shared, rng.random(len(q)), rng.random((len(prob), len(q))))
        right = (luck < prob[:, q]).mean(1)
        out.append([tau(found[r][:, q].mean(1), right) for r in RULES])
    return np.array(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", required=True)
    args = ap.parse_args()
    qa = {r["source_chunk_id"]: r
          for r in json.loads((ROOT / "data/qa/ohrbench.json").read_text(encoding="utf-8"))}
    text = {k: v for k, v in qa.items() if v["evidence_source"] == "text"}
    for budget in (1000, 2000):
        answer_test.BUDGET = budget
        cases, _ = answer_test.load_cases(args.dir, qa)
        cases = [c for c in cases if c["id"] in text]
        tools, ids = sorted({c["tool"] for c in cases}), sorted(text)
        row, col = {t: i for i, t in enumerate(tools)}, {q: i for i, q in enumerate(ids)}
        found = {r: np.zeros((len(tools), len(ids))) for r in RULES}
        prob = np.zeros((len(tools), len(ids)))
        for c in cases:
            at = row[c["tool"]], col[c["id"]]
            prob[at] = RIGHT[c["outcome"]]
            for r in RULES:
                found[r][at] = c[r]
        docs = np.array([text[q]["source_doc"] for q in ids])
        print(f"{budget} words. chunker: page span region expected-correct")
        for t in tools:
            print(f"  {t}: " + " ".join(f"{found[r][row[t]].mean():.3f}" for r in RULES)
                  + f" {prob[row[t]].mean():.3f}")
        exact = [tau(found[r].mean(1), prob.mean(1)) for r in RULES]
        print("  tau with expected answers: " + " ".join(f"{r} {v:.2f}" for r, v in zip(RULES, exact)))
        rng = np.random.default_rng(0)
        for size in (500, 1000, 2666):
            got = simulate(found, prob, docs, size, rng)
            parts = []
            for i, r in ((1, "span"), (2, "region")):
                d = got[:, i] - got[:, 0]
                lo, hi = np.percentile(d, [2.5, 97.5])
                parts.append(f"{r}-page {d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}], above 0 in {np.mean(d > 0):.0%}")
            print(f"  {size} questions x {len(tools)}: " + "; ".join(parts)
                  + f"; cost ${size * len(tools) * (budget * 1.95 * answer_test.PRICE_IN + 6e-6):.2f}")


if __name__ == "__main__":
    main()
