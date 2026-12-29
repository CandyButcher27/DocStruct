"""Look for the OHR-Bench faults in FinanceBench. Free: chunkers and labels, no paid model.

Fixed before any result was seen (2026-12-29). FinanceBench is 150 questions written by
finance experts over 84 company reports; its evidence is copied text, often a whole table.
The same four checks as on OHR-Bench, each evidence counted as one item:

1. Markup    share of items a text rule finds only once markup is stripped, or loses by it,
             and whether the chunker order changes (scripts/rescore_markup.py).
2. Length    whether the order changes from "top 5 chunks" to "first N words".
3. Rules     share of items on which page, span and region do not agree.
4. Evidence  of 100 questions, how many can be answered from the marked evidence, and how
             often the evidence contradicts the reference. Two models label, one settles.

LumberChunker is left out: its saved answers cover OHR-Bench only. An item is "table" when at
least 5 of its lines, and 20% of them, hold a number and no word; else "text".

    python scripts/second_benchmark.py items               # one id per evidence, for the chunker run
    python scripts/second_benchmark.py sheets --out DIR    # the two labelling sheets
"""

import argparse
import json
import random
import re
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GOLD = "https://raw.githubusercontent.com/patronus-ai/financebench/main/data/financebench_open_source.jsonl"


def kind(text):
    lines = [x.strip() for x in text.split("\n") if x.strip()]
    numbers = sum(bool(re.search(r"\d", x)) and not re.search(r"[A-Za-z]{2}", x) for x in lines)
    return "table" if numbers >= 5 and numbers >= 0.2 * len(lines) else "text"


def items():
    seen, out = defaultdict(int), []
    for r in json.loads((ROOT / "data/qa/financebench.json").read_text(encoding="utf-8")):
        seen[r["source_chunk_id"]] += 1
        out.append({**r, "source_chunk_id": f"{r['source_chunk_id']}_{seen[r['source_chunk_id']]}",
                    "evidence_source": kind(r["answer_span"])})
    return out


def spread(rows, n, doc, seed):
    """``n`` rows, one document after the other in random order."""
    rng, groups = random.Random(seed), defaultdict(list)
    for r in rows:
        groups[r[doc]].append(r)
    queues = [rng.sample(g, len(g)) for _, g in sorted(groups.items())]
    rng.shuffle(queues)
    out = []
    while len(out) < n and any(queues):
        out += [q.pop() for q in queues if q]
    return out[:n]


def sheets(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(GOLD, timeout=60) as resp:
        finance = [json.loads(x) for x in resp.read().decode("utf-8").splitlines() if x.strip()]
    ohr = json.loads((ROOT / "data/qa/ohrbench.json").read_text(encoding="utf-8"))
    parts = {
        "financebench": [(r["financebench_id"], r["question"], r["answer"], [e["evidence_text"] for e in r["evidence"]])
                         for r in spread(finance, 100, "doc_name", 21)],
        "ohrbench": [(r["source_chunk_id"], r["question"], r["answer"], [r["answer_span"]])
                     for source in ("table", "text")
                     for r in spread([x for x in ohr if x["evidence_source"] == source], 50, "source_doc", 22)]}
    for name, cases in parts.items():
        random.Random(23).shuffle(cases)
        (folder / f"{name}_ids.txt").write_text("\n".join(c[0] for c in cases) + "\n", encoding="utf-8")
        body = "\n".join(
            f"## Case {i}\n\nQuestion: {q}\n\nReference answer: {a}\n\nEvidence:\n\n```\n"
            + "\n\n[next evidence]\n\n".join(re.sub(r"\s*\n\s*", "\n", e.strip()) for e in ev) + "\n```\n"
            for i, (_, q, a, ev) in enumerate(cases, 1))
        (folder / f"{name}_sheet.md").write_text(INTRO + body, encoding="utf-8")
        print(name, len(cases), "cases", len(body.split()), "words")


INTRO = """# Label 100 evidences

Each case has a question, a reference answer and the evidence that a benchmark marks for it: text
copied from a PDF page. Tables may appear with one cell on each line, or as LaTeX with `&` between
cells.

Decide two things for each case.

**label**: is the evidence alone enough to give the reference answer?

- `yes`: a careful reader could work out the reference answer from this evidence, without guessing.
  Arithmetic, comparison and common finance knowledge (such as how a ratio is defined) are fine.
  Spelling mistakes from text recognition are fine if the meaning is clear.
- `no`: something needed is missing, ambiguous or wrong, such as a column heading, a year, a unit or
  a row that the answer depends on; or the evidence gives a different answer.
- `unsure`: you really can not decide.

**why**: one word. `ok` for yes. For no or unsure: `heading` (a row or value is there, but not the
heading, year, unit or name needed to read it), `rows` (other rows or facts are missing), `conflict`
(the evidence contradicts the question or the reference answer), or `other`.

Rules:

- Use only the evidence shown. Do not use other cases, other files, the web or any earlier result.
- Judge every case yourself by reading it. Do not write a script that decides.
- Work out the answer from the evidence first, then compare it with the reference. A number that
  merely appears is not enough: it must be clear that it is the one asked for.
- Label all 100 cases.

Write the result as CSV with the header `case,label,why,reason`, one line per case, the reason in at
most 15 words, in double quotes.

"""


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("what", choices=("items", "sheets"))
    ap.add_argument("--out", default="data/qa/financebench_items.json")
    args = ap.parse_args()
    if args.what == "sheets":
        sheets(Path(args.out))
        return
    rows = items()
    Path(args.out).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(len(rows), "items,", sum(r["evidence_source"] == "table" for r in rows), "tables")


if __name__ == "__main__":
    main()
