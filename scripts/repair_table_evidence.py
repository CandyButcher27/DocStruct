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
import html
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import answer_test  # noqa: E402
from docstruct.eval.markup import strip_markup  # noqa: E402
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


SHOWN = {r"\\checkmark": "\u2713", r"\\Omega": "\u03a9", r"\\times": "\u00d7", r"\\pm": "\u00b1",
         r"\\(?:right|to)arrow|\\rightarrow": "\u2192", r"\\\$": "\uff04", r"\\&": "\uff06", r"\\#": "\uff03"}


def plain(text):
    """``strip_markup`` for a reader: symbols that carry meaning stay visible."""
    for pattern, sign in SHOWN.items():
        text = re.sub(pattern, f" {sign} ", text)
    text = strip_markup(text)
    for wide, sign in (("\uff04 ", "$"), ("\uff04", "$"), ("\uff06", "&"), ("\uff03", "#")):
        text = text.replace(wide, sign)
    return text


def as_html(text):
    """Repaired evidence as captions and a plain table, for a person to read."""
    out, rows = [], []
    for piece in re.split(r"\\\\(?:\n|$)", re.sub(r"(\\multirow)\[\w+\]", r"\1", text)):
        lines = piece.split("\n")
        first = next((i for i, x in enumerate(lines) if "&" in x or "\\multi" in x), len(lines))
        if rows and first == len(lines) and piece.strip() and not re.match(r"\([a-z\d]\)", piece):
            first = 0                                  # a row with one cell and no markup
        for line in lines[:first]:
            if line.strip():
                (rows if rows else out).append(("p", line) if rows else f"<p>{html.escape(plain(line))}</p>")
        cells = []
        for cell in re.split(r"(?<!\\)&", " ".join(lines[first:])) if first < len(lines) else []:
            wide = re.search(r"\\multicolumn\{(\d+)\}", cell)
            cells.append(f"<td colspan={int(wide.group(1)) if wide else 1}>{html.escape(plain(cell))}</td>")
        if cells:
            rows.append(("tr", "".join(cells)))
    table = "".join(f"<tr>{x}</tr>" for kind, x in rows if kind == "tr")
    notes = "".join(f"<p>{html.escape(plain(x))}</p>" for kind, x in rows if kind == "p")
    return "".join(out) + f"<table>{table}</table>" + notes


def check_page(items):
    cases = "".join(
        f"<section><h2>{i}. {html.escape(r['question'])}</h2><p>Reference answer: <b>{html.escape(str(r['answer']))}"
        f"</b></p><div>{as_html(r['repaired'])}</div><p class=pick>Is this enough to give the answer? "
        + "".join(f"<label><input type=radio name='{r['source_chunk_id']}' value={v}> {v}</label> "
                  for v in ("yes", "no", "unsure")) + "</p></section>"
        for i, r in enumerate(items, 1))
    return """<!DOCTYPE html><meta charset=utf-8><meta name=viewport content="width=device-width">
<title>Check 100 repaired table evidences</title><style>
body{font:16px/1.5 system-ui,sans-serif;max-width:900px;margin:auto;padding:16px 16px 90px;color:#222;background:#fff}
section{border-top:1px solid #ccc;padding:12px 0}h2{font-size:18px}div{overflow-x:auto;background:#f6f6f6;padding:8px}
table{border-collapse:collapse}td{border:1px solid #bbb;padding:3px 8px}label{margin-right:16px}
footer{position:fixed;bottom:0;left:0;right:0;background:#222;color:#fff;padding:12px 16px}button{font:inherit}
</style><h1>Check 100 repaired table evidences</h1><p>For each question, look only at the grey box.
Choose yes if it is enough to give the reference answer, no if something is missing or wrong.
Your choices are kept in this browser. When you stop, press the button and paste the text to Claude.</p>
""" + cases + """<footer><span id=n></span> <button id=copy>Copy my answers</button></footer><script>
const key='check100-2',got=JSON.parse(localStorage.getItem(key)||'{}'),all=document.querySelectorAll('section').length;
const show=()=>{document.getElementById('n').textContent=Object.keys(got).length+' of '+all+' done.'};
document.querySelectorAll('input').forEach(x=>{x.checked=got[x.name]===x.value;
x.addEventListener('change',()=>{got[x.name]=x.value;localStorage.setItem(key,JSON.stringify(got));show()})});
document.getElementById('copy').addEventListener('click',e=>{
const names=[...document.querySelectorAll('section')].map(s=>s.querySelector('input').name);
const t=document.createElement('textarea');t.value=names.map((n,i)=>(i+1)+' '+(got[n]||'-')).join('\\n');
document.body.append(t);t.select();document.execCommand('copy');t.remove();e.target.textContent='Copied'});
show()</script>"""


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
    seen = set((ROOT / "reports/repair/first_100_ids.txt").read_text(encoding="utf-8").split())
    fresh = [r for r in fixed if r["source_chunk_id"] not in seen]
    size = [len(r["repaired"].split()) for r in fixed]
    old = [len(r["answer_span"].split()) for r in fixed]
    whole = [len(r["page"].split()) for r in fixed]
    print(f"{len(qa)} table questions, {len(pages)} pages, {dict(Counter(r['status'] for r in qa))}")
    print(f"words, median and 95th percentile: original {np.percentile(old, [50, 95])}, "
          f"repaired {np.percentile(size, [50, 95])}, page {np.percentile(whole, [50, 95])}")

    (out / "check_100.html").write_text(check_page(by_document(fresh, CHECK, 12)), encoding="utf-8")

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
