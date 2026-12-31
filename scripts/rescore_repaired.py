"""Score the eight chunkers' table questions again with the repaired evidence. Free, no model.

Fixed before it was run (2026-12-29): same retrieved text (first 2,000 words), same rules and
thresholds, markup removed on both sides. Only the evidence changes, for table questions.
Two results: how often the rules disagree, and how often each rule agrees with the 250 saved
answers of the small test (weights and document intervals as in ``answer_test.py``).

    python scripts/rescore_repaired.py --dir runs --evidence out/table_evidence.json
"""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import answer_test  # noqa: E402
from docstruct.eval.markup import strip_markup  # noqa: E402
from docstruct.eval.relevance import is_relevant, is_relevant_region  # noqa: E402

RULES = ("page", "span", "region", "span repaired", "region repaired")


def rescore(cases, chunks, evidence):
    clean = {}
    for case in cases:
        pool, gold = chunks[case["tool"], case["doc"]], strip_markup(evidence[case["id"]])
        part = [pool[i] for i in case["ranked"]]
        texts = answer_test.cut([c["text"] for c in part], [max(c["words"], 1) for c in part])
        texts = [clean.setdefault(t, strip_markup(t)) for t in texts]
        case["span repaired"] = any(is_relevant(t, gold) for t in texts)
        case["region repaired"] = any(is_relevant_region(t, gold) for t in texts)


def report(cases, answers):
    out = ["# Table questions scored with repaired evidence", "",
           "First 2,000 words retrieved, markup removed. Share of table questions found.", "",
           "| chunker | " + " | ".join(RULES) + " |", "|---" * (len(RULES) + 1) + "|"]
    tools = defaultdict(list)
    for c in cases:
        tools[c["tool"]].append(c)
    for tool, part in sorted(tools.items(), key=lambda t: -np.mean([c["span repaired"] for c in t[1]])):
        out.append(f"| {tool} | " + " | ".join(f"{np.mean([c[r] for c in part]):.3f}" for r in RULES) + " |")
    for name, rules in (("as marked", RULES[:3]), ("repaired", ("page",) + RULES[3:])):
        split = np.mean([len({bool(c[r]) for r in rules}) > 1 for c in cases])
        out.append(f"\nThe three rules disagree on {split:.1%} of cases with the evidence {name}.")

    cells = Counter(c["outcome"] for c in cases)
    known = {(c["tool"], c["id"]): c for c in cases}
    part = [(known[a["tool"], a["question_id"]], a["correct"] == "1") for a in answers
            if a["arm"] == "retrieved" and a["evidence"] == "table"]
    asked = Counter(c["outcome"] for c, _ in part)
    weight = np.array([cells[c["outcome"]] / asked[c["outcome"]] for c, _ in part])
    right = np.array([ok for _, ok in part])
    docs = sorted({c["doc"] for c, _ in part})
    at = np.array([docs.index(c["doc"]) for c, _ in part])
    rng = np.random.default_rng(0)
    draws = np.vstack([np.ones(len(docs)), [np.bincount(rng.integers(0, len(docs), len(docs)),
                                                        minlength=len(docs)) for _ in range(4000)]])
    w = weight * draws[:, at]
    agree = {r: (w * (np.array([bool(c[r]) for c, _ in part]) == right)).sum(1) / np.maximum(w.sum(1), 1e-9)
             for r in RULES}
    out += ["", f"Agreement with a correct answer, {len(part)} saved answers.", "",
            "| rule | agree [95%] |", "|---|---|"]
    rows = [(r, agree[r]) for r in RULES] + [
        (f"{a} minus {b}", agree[a] - agree[b]) for a, b in (
            ("span repaired", "span"), ("region repaired", "region"),
            ("span repaired", "page"), ("region repaired", "page"))]
    for name, v in rows:
        lo, hi = np.percentile(v[1:], [2.5, 97.5])
        out.append(f"| {name} | {v[0]:.1%} [{lo:.1%}, {hi:.1%}] |")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--evidence", required=True)
    ap.add_argument("--out", default="out/rescore.md")
    args = ap.parse_args()
    qa = {r["source_chunk_id"]: r
          for r in json.loads((ROOT / "data/qa/ohrbench.json").read_text(encoding="utf-8"))}
    evidence = {r["source_chunk_id"]: r["repaired"]
                for r in json.loads(Path(args.evidence).read_text(encoding="utf-8"))}
    cases, chunks = answer_test.load_cases(args.dir, qa)
    cases = [c for c in cases if c["kind"] == "table"]
    rescore(cases, chunks, evidence)
    with open(ROOT / "reports/answers/small_test_answers.csv", encoding="utf-8") as fh:
        text = report(cases, list(csv.DictReader(fh)))
    Path(args.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
