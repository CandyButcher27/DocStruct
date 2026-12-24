"""Reading-order score on real multi-column pages (olmOCR-bench order tests).

A test passes when some match of its `before` text starts ahead of some match of its
`after` text in the parsed page. Text is compared as letters and digits only, so
hyphenation, spacing and punctuation never decide a test. A page that raises scores zero.

    python scripts/fetch_olmocr_order.py
    python scripts/score_order.py --out reports/order.json
    python scripts/score_order.py --set GUTTER_MIN_LINES=6
    python scripts/score_order.py --system rowwise     # control: ignores columns
    python scripts/score_order.py --system pymupdf4llm # another tool
    python scripts/score_order.py --system stream      # control: order of the PDF's own text stream

Not comparable with the olmOCR leaderboard: they keep punctuation, consider every fuzzy
match, and also run on scans.
"""

from __future__ import annotations

import argparse
import ast
import collections
import json
import sys
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


# Other tools, through the adapters of the retrieval benchmark: their chunks in order.
TOOLS = ("pymupdf4llm", "unstructured", "docling")


def squash(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text or "").lower() if c.isalnum())


def fuzzy_start(needle, hay, max_diffs):
    """Start of the substring of `hay` nearest to `needle`, or None beyond `max_diffs` edits."""
    # With at most d edits, one of d + 1 equal pieces is intact: look only around those.
    size = len(needle) // (max_diffs + 1)
    if not size:
        return None
    spots, reach = set(), len(needle) + max_diffs
    for k in range(max_diffs + 1):
        at = hay.find(needle[k * size:(k + 1) * size])
        while at >= 0:
            spots.add(max(0, at - reach))
            at = hay.find(needle[k * size:(k + 1) * size], at + 1)
    best = (max_diffs + 1, None)
    for lo in sorted(spots):
        best = min(best, _nearest(needle, hay[lo:lo + 2 * reach + size], lo, max_diffs), key=lambda b: b[0])
    return best[1]


def _nearest(needle, hay, offset, max_diffs):
    """(cost, start) by Sellers' algorithm: edit distance where a match may begin anywhere."""
    prev = [(i, offset) for i in range(len(needle) + 1)]      # (cost, start) per needle prefix
    best = (max_diffs + 1, None)
    for j, c in enumerate(hay, offset + 1):
        row = [(0, j)]
        for i, n in enumerate(needle, 1):
            row.append(min((prev[i - 1][0] + (n != c), prev[i - 1][1]),
                           (prev[i][0] + 1, prev[i][1]), (row[i - 1][0] + 1, row[i - 1][1])))
        if row[-1][0] < best[0]:
            best = row[-1]
        prev = row
    return best


def starts(needle, hay, max_diffs):
    """Every exact match; only if there is none, the nearest fuzzy one."""
    out, at = [], hay.find(needle)
    while at >= 0:
        out.append(at)
        at = hay.find(needle, at + 1)
    if out or not max_diffs:
        return out
    near = fuzzy_start(needle, hay, max_diffs)
    return [] if near is None else [near]


def outcome(test, hay):
    before, after = (starts(squash(test[k]), hay, test["max_diffs"]) for k in ("before", "after"))
    if not (before and after):
        return "lost"
    return "pass" if min(before) < max(after) else "wrong order"


_loaded = {}   # one per worker process: Docling loads models


def page_text(path, system, overrides):
    if system == "rowwise":
        import pdfplumber

        with pdfplumber.open(path) as pdf:
            return "\n".join(p.extract_text() or "" for p in pdf.pages)
    if system == "stream":
        import pypdfium2

        return "\n".join(p.get_textpage().get_text_range() for p in pypdfium2.PdfDocument(path))
    if system in TOOLS:
        if system not in _loaded:
            from docstruct.eval.adapters import build_adapter

            _loaded[system] = build_adapter(system)
        return "\n".join(c.text for c in _loaded[system].chunk(path))
    import docstruct

    return docstruct.parse(path, config=overrides or None).text


def score_page(job):
    path, tests, system, overrides = job
    try:
        hay, error = squash(page_text(path, system, overrides)), None
    except Exception as err:
        hay, error = "", f"{type(err).__name__}: {err}"
    return {"pdf": Path(path).name, "error": error, "tests": {t["id"]: outcome(t, hay) for t in tests}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=ROOT / "data" / "olmocr_order")
    ap.add_argument("--system", choices=("docstruct", "rowwise", "stream", *TOOLS), default="docstruct")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="config override")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="first N pages")
    ap.add_argument("--out")
    args = ap.parse_args()

    by_pdf = collections.defaultdict(list)
    for t in json.loads((Path(args.data) / "tests.json").read_text(encoding="utf-8")):
        by_pdf[t["pdf"]].append(t)
    overrides = {k: ast.literal_eval(v) for k, v in (s.split("=", 1) for s in args.set)}
    jobs = [(str(Path(args.data) / p), by_pdf[p], args.system, overrides) for p in sorted(by_pdf)][: args.limit or None]
    with ProcessPoolExecutor(args.workers) as pool:
        pages = list(pool.map(score_page, jobs))

    counts = collections.Counter(o for p in pages for o in p["tests"].values())
    total = sum(counts.values())
    failed = [p for p in pages if p["error"]]
    print(f"{args.system} {overrides or ''}: {counts['pass']}/{total} order tests pass = {counts['pass'] / total:.4f} "
          f"on {len(pages)} pages ({counts['wrong order']} wrong order, {counts['lost']} text not found)")
    for p in failed:
        print(f"  FAILED {p['pdf']}: {p['error'][:140]}")
    if args.out:
        Path(args.out).write_text(json.dumps({"system": args.system, "config": overrides, "pass_rate": counts["pass"] / total,
                                              "counts": counts, "pages": pages}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
