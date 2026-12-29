"""Repair OHR-Bench table evidence and test whether the repaired text answers the question.

Fixed before any answer was seen (2026-12-29): the repair rules in
``docstruct/eval/table_evidence.py`` see the marked evidence and the benchmark's own page
text only. Every table question is asked twice, with the evidence as marked and as repaired.
200 of them are also asked with the whole page, which shows the best a repair could reach.
Main result: repaired minus original, share answered correctly, all table questions,
unrepaired ones included, 95% interval from resampling documents.

    python scripts/repair_table_evidence.py --pages OHR-Bench.parquet           # free
    python scripts/repair_table_evidence.py --pages OHR-Bench.parquet --paid    # needs a key
"""

import argparse
import json
import os
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import answer_test  # noqa: E402
from docstruct.eval.table_evidence import repair  # noqa: E402

MAX_CALLS, MAX_DOLLARS = 4500, 0.50
PAGE_ARM, CHECK = 200, 100
ARMS = ("original", "repaired", "page")


def load_pages(path, qa):
    import pyarrow.parquet as pq

    manifest = json.loads((ROOT / "reports/ohrbench_manifest.json").read_text(encoding="utf-8"))
    names = {m["ohr_doc_name"]: m["file"] for m in manifest}
    want = {(r["source_doc"], r["page_num"]) for r in qa}
    pages = {}
    for r in pq.read_table(path, columns=["doc_name", "page_idx", "gt_text"]).to_pylist():
        key = names.get(r["doc_name"]) or names.get(r["doc_name"].replace("paper/", "academic/"))
        if (key, int(r["page_idx"])) in want:
            pages[key, int(r["page_idx"])] = r["gt_text"] or ""
    return pages


def by_document(items, n, seed):
    """``n`` items, one document after the other in random order, so no long report dominates."""
    rng, groups = random.Random(seed), defaultdict(list)
    for item in sorted(items, key=lambda r: r["source_chunk_id"]):
        groups[item["source_doc"]].append(item)
    queues = [rng.sample(g, len(g)) for g in groups.values()]
    rng.shuffle(queues)
    out = []
    while len(out) < n and any(queues):
        out += [q.pop() for q in queues if q]
    return out[:n]


def ask(client, question, answer, text):
    said = client.ask(answer_test.READ, f"[Passage 1]\n{text}\n\nQuestion: {question}", 200)
    right = answer_test.quick_grade(said, answer)
    if right is None:
        verdict = client.ask(answer_test.GRADE, f"Question: {question}\nReference answer: {answer}\n"
                                                f"Answer: {said}", 5)
        right = verdict.upper().startswith("CORRECT")
    return said, bool(right)


def compare(rows, a, b):
    """Share correct for ``b`` minus ``a`` on the questions both arms answered, with a 95% interval."""
    got = defaultdict(dict)
    for r in rows:
        got[r["id"], r["doc"]][r["arm"]] = r["correct"]
    pairs = [(doc, v[a], v[b]) for (_, doc), v in got.items() if a in v and b in v]
    docs = sorted({p[0] for p in pairs})
    n = np.array([sum(p[0] == d for p in pairs) for d in docs], float)
    diff = np.array([sum(p[2] - p[1] for p in pairs if p[0] == d) for d in docs], float)
    rng = np.random.default_rng(0)
    pick = rng.integers(0, len(docs), (5000, len(docs)))
    lo, hi = np.percentile(diff[pick].sum(1) / n[pick].sum(1), [2.5, 97.5])
    first, second = (np.mean([p[i] for p in pairs]) for i in (1, 2))
    return len(pairs), first, second, lo, hi


def report(rows, client, failed):
    out = ["# Does the repaired table evidence answer the question?", "",
           f"{answer_test.MODEL}, thinking off. {client.calls} calls, ${client.dollars:.3f}. "
           f"{failed} questions failed.", "",
           "| questions | n | first | second | difference [95%] |", "|---|---|---|---|---|"]
    kinds = [("all", rows)] + [(s, [r for r in rows if r["status"] == s])
                               for s in ("repaired", "prose", "not found")]
    for name, part in kinds:
        for a, b in (("original", "repaired"), ("repaired", "page")):
            if {a, b} <= {r["arm"] for r in part}:
                n, x, y, lo, hi = compare(part, a, b)
                out.append(f"| {name}: {a}, {b} | {n} | {x:.1%} | {y:.1%} | "
                           f"{y - x:+.1%} [{lo:+.1%}, {hi:+.1%}] |")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pages", required=True)
    ap.add_argument("--out", default="out")
    ap.add_argument("--paid", action="store_true")
    args = ap.parse_args()

    qa = [r for r in json.loads((ROOT / "data/qa/ohrbench.json").read_text(encoding="utf-8"))
          if r["evidence_source"] == "table"]
    pages = load_pages(args.pages, qa)
    for r in qa:
        page = pages.get((r["source_doc"], r["page_num"]), "")
        r["page"], (r["repaired"], r["status"]) = page, repair(r["answer_span"], page)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    keep = ("source_chunk_id", "source_doc", "page_num", "status", "answer_span", "repaired")
    (out / "table_evidence.json").write_text(
        json.dumps([{k: r[k] for k in keep} for r in qa], indent=1), encoding="utf-8")
    # One letter per question in file order: Repaired, Prose, Not found; small if the page has no table.
    print("status " + "".join(r["status"][0].upper() if "tabular" in r["page"] else r["status"][0]
                              for r in qa))
    fixed = [r for r in qa if r["status"] == "repaired"]
    size = [len(r["repaired"].split()) for r in fixed]
    old = [len(r["answer_span"].split()) for r in fixed]
    whole = [len(r["page"].split()) for r in fixed]
    print(f"{len(qa)} table questions, {len(pages)} pages, {dict(Counter(r['status'] for r in qa))}")
    print(f"words, median and 95th percentile: original {np.percentile(old, [50, 95])}, "
          f"repaired {np.percentile(size, [50, 95])}, page {np.percentile(whole, [50, 95])}")

    sheet = ["# 100 repaired table evidences to check", "",
             "For each case, read the evidence and the question. Write yes if the evidence alone is "
             "enough to give the reference answer, no if something is missing or wrong.", ""]
    for i, r in enumerate(by_document(fixed, CHECK, 11), 1):
        sheet += [f"## {i}. {r['question']}", "", f"Reference answer: {r['answer']}", "",
                  "```", r["repaired"].replace("```", ""), "```", "", "Enough (yes or no): ", ""]
    (out / "check_100.md").write_text("\n".join(sheet), encoding="utf-8")

    whole_page = {r["source_chunk_id"] for r in random.Random(7).sample(
        sorted((r for r in qa if r["page"]), key=lambda r: r["source_chunk_id"]), PAGE_ARM)}
    jobs = [(r, arm) for r in qa for arm in ARMS if arm != "page" or r["source_chunk_id"] in whole_page]
    text = {"original": "answer_span", "repaired": "repaired", "page": "page"}
    tokens = sum(len(r[text[a]]) / 2.5 + 400 for r, a in jobs)
    print(f"{len(jobs)} questions to ask, about ${tokens * answer_test.PRICE_IN + 205 * len(jobs) * answer_test.PRICE_OUT:.2f}"
          f" at most; caps {MAX_CALLS} calls, ${MAX_DOLLARS:.2f}")
    if not args.paid:
        return 0

    answer_test.MAX_CALLS, answer_test.MAX_DOLLARS = MAX_CALLS, MAX_DOLLARS
    client, rows, failed = answer_test.Client(os.environ["DEEPINFRA_API_KEY"]), [], []

    def one(job):
        r, arm = job
        try:
            said, right = ask(client, r["question"], r["answer"], r[text[arm]])
            rows.append({"id": r["source_chunk_id"], "doc": r["source_doc"], "status": r["status"],
                         "arm": arm, "answer": said, "gold": r["answer"], "correct": right})
        except Exception as err:  # noqa: BLE001 - keep every answer already paid for
            failed.append(f"{arm} {r['source_chunk_id']}: {type(err).__name__} {err}")

    one(jobs[0])
    if failed:
        print(failed[0])
        return 1
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(one, jobs[1:]))
    rows.sort(key=lambda r: (r["arm"], r["id"]))
    (out / "repair_answers.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    table = report(rows, client, len(failed))
    (out / "repair.md").write_text(table, encoding="utf-8")
    print(table)
    print("\n".join(failed[:20]))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
