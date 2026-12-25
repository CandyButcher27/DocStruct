"""DocStruct against other PDF parsers on held-out pages, one verdict per kind of document.

    python scripts/compare.py data slides                         # fill the cache
    python scripts/compare.py run docling slides --limit 2        # parse and score
    python scripts/compare.py report results/*.json               # verdicts

Rules, fixed before the first run on these pages (notes.md, Stage 51):
- Each kind has one deciding measure and one guard measure (TYPES). No overall score.
- A tool is compared on the pages that it and DocStruct both finished; failures are listed apart.
- 95% intervals of the mean difference: bootstrap over source documents, 10,000 draws,
  Bonferroni for the number of tools compared.
- ahead / behind: the interval lies beyond +0.02 / -0.02. level: it lies within them.
  Anything else is unclear.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import pickle
import statistics
import sys
import tempfile
import time
import traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import TimeoutError as Late
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
CACHE = ROOT / ".cache" / "compare"
PAGE_SECONDS = 900
MARGIN = 0.02

# kind: (deciding suite and measure, guard suite and measure)
TYPES = {
    "1 Scanned PDFs": (("scans_real", "passage_read"), ("scans_made", "word_f1")),
    "2 Complex tables": (("tables_crops", "teds"), ("tables_real", "cell_tests")),
    "3 Technical manuals": (("manuals", "headings"), ("manuals", "paragraph_in_chunk")),
    "4 Forms": (("forms", "answer_after_question"), ("forms", "word_f1")),
    "5 Reports with figures": (("figures", "captions"), ("figures", "figure_words")),
    "6 Magazines, newspapers": (("magazines", "ordered_pairs"), ("magazines", "no_leak")),
    "7 Presentations": (("slides", "headings"), ("slides", "ordered_pairs")),
    "8 Mixed content": (("mixed", "ordered_pairs"), ("mixed", "word_f1")),
    "Indian languages": (("indic", "characters"), ("indic", "word_f1")),
}
OURS = "docstruct_paddle"
RIVALS = ("docling", "docling_tesseract", "unstructured", "ppstructure", "pymupdf4llm", "easyocr")
# The engine that docs/API.md names for these two; Tesseract reads the other Indian languages.
PADDLE_READS = {"Tamil", "Telugu", "English"}


def samples(suite, limit=None):
    import compare_data

    path = CACHE / "data" / f"{suite}-{limit or 'all'}.pickle"
    if not path.exists():
        items = compare_data.load(suite, limit)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(items))
    return pickle.loads(path.read_bytes())  # written by the line above, never downloaded


def _parse(job):
    import compare_tools

    system, pdf, languages = job
    if sys.platform == "linux":  # out of memory, the kernel ends this process and not the runner
        Path("/proc/self/oom_score_adj").write_text("1000")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp, "page.pdf")
        path.write_bytes(pdf)
        start = time.perf_counter()
        try:
            out = compare_tools.SYSTEMS[system](str(path), languages)
        except compare_tools.Unsupported as exc:
            return {"unsupported": str(exc)[:200]}
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {exc}"[:300], "trace": traceback.format_exc()[-1500:]}
        return {**out, "seconds": time.perf_counter() - start}


def run(system, suite, limit, shard, shards):
    import compare_metrics

    want = json.loads((ROOT / ".github" / "again.json").read_text())[suite]
    items = [i for i in samples(suite, limit) if compare_name(i["id"]) in want]
    assert len(items) == len(want)
    items = items[shard::shards]
    context = multiprocessing.get_context("spawn")
    pool = ProcessPoolExecutor(1, mp_context=context)
    folder = CACHE / "out" / f"{system}-{suite}-{limit or 'all'}"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for n, item in enumerate(items):
        kept = folder / f"{compare_name(item['id'])}.json"
        if kept.exists():
            out = json.loads(kept.read_text(encoding="utf-8"))
        else:
            language = item.get("language", "en")
            if n and language != items[n - 1].get("language", "en"):
                # Models of the language before would stay in memory.
                pool.shutdown()
                pool = ProcessPoolExecutor(1, mp_context=context)
            job = pool.submit(_parse, (system, item["pdf"], ("en",) if language == "en" else (language, "en")))
            try:
                # The first page also loads the models.
                out = job.result(PAGE_SECONDS * (4 if n == 0 else 1))
            except Late:
                for process in list(pool._processes.values()):
                    process.kill()
                pool = ProcessPoolExecutor(1, mp_context=context)
                out = {"error": f"over {PAGE_SECONDS} s"}
            except Exception as exc:  # the worker died, for example out of memory
                pool = ProcessPoolExecutor(1, mp_context=context)
                out = {"error": f"{type(exc).__name__}: {exc}"[:300]}
            kept.write_text(json.dumps(out), encoding="utf-8")
        row = {"system": system, "suite": suite, **{k: item[k] for k in ("id", "group", "doc")}}
        for key in ("error", "unsupported", "seconds"):
            if key in out:
                row[key] = out[key]
        if "elements" in out:
            row["scores"] = compare_metrics.score(item, out)
        elif "trace" in out and sum("error" in r for r in rows) < 2:
            print(out["trace"], file=sys.stderr)
        rows.append(row)
        if n % 10 == 0:
            print(f"{n + 1}/{len(items)} {row.get('seconds') or row.get('error') or row.get('unsupported')}", flush=True)
    return rows


def compare_name(ident):
    import hashlib

    return hashlib.sha256(ident.encode()).hexdigest()[:24]


# --- Report -------------------------------------------------------------------

def interval(gaps_by_doc, tools, draws=10_000):
    import numpy as np

    rng = np.random.default_rng(0)
    sums = np.array([sum(g) for g in gaps_by_doc])
    sizes = np.array([len(g) for g in gaps_by_doc])
    picks = rng.integers(0, len(sums), (draws, len(sums)))
    means = sums[picks].sum(1) / sizes[picks].sum(1)
    tail = 0.025 / max(tools, 1)
    return float(np.quantile(means, tail)), float(np.quantile(means, 1 - tail))


def verdict(low, high):
    if low > MARGIN:
        return "ahead"
    if high < -MARGIN:
        return "behind"
    return "level" if low >= -MARGIN and high <= MARGIN else "unclear"


def recommended(rows):
    """DocStruct as its documentation says to use it: the engine follows the language."""
    out = []
    for r in rows:
        if r["suite"] == "indic":
            engine = "docstruct_paddle" if r["group"] in PADDLE_READS else "docstruct_tesseract"
            if r["system"] == engine:
                out.append({**r, "system": "docstruct"})
        elif r["system"] == OURS:
            out.append({**r, "system": "docstruct"})
    return out


def table(rows, suite, measure):
    """Lines of one measure: every system, its mean, and the difference to DocStruct."""
    scored = defaultdict(dict)
    counts = defaultdict(lambda: [0, 0, 0])
    seconds = defaultdict(list)
    for r in rows:
        if r["suite"] != suite:
            continue
        counts[r["system"]][0] += 1
        counts[r["system"]][1] += "error" in r
        counts[r["system"]][2] += "unsupported" in r
        if "seconds" in r:
            seconds[r["system"]].append(r["seconds"])
        if (value := r.get("scores", {}).get(measure)) is not None:
            scored[r["system"]][r["id"]] = (value, r["doc"])
    ours = scored.get("docstruct", {})
    rivals = [s for s in RIVALS if set(scored.get(s, {})) & set(ours)]
    out = []
    for system in sorted(counts, key=lambda s: -statistics.fmean(v for v, _ in scored[s].values()) if scored.get(s) else 9):
        found = scored.get(system, {})
        line = {"system": system, "pages": len(found), "failed": counts[system][1], "unsupported": counts[system][2],
                "mean": statistics.fmean(v for v, _ in found.values()) if found else None,
                "seconds": statistics.median(seconds[system]) if seconds[system] else None}
        both = sorted(set(found) & set(ours))
        if system != "docstruct" and both:
            gaps = defaultdict(list)
            for ident in both:
                gaps[found[ident][1]].append(ours[ident][0] - found[ident][0])
            low, high = interval(list(gaps.values()), len(rivals) if system in rivals else 1)
            line.update(gap=statistics.fmean(g for gs in gaps.values() for g in gs), low=low, high=high, both=len(both),
                        docs=len(gaps), verdict=verdict(low, high))
        out.append(line)
    return out


def show(lines) -> str:
    def number(value, form):
        return "" if value is None else format(value, form)

    out = ["| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |",
           "|---|---|---|---|---|---|---|---|"]
    for r in lines:
        gap = f"{r['gap']:+.3f} [{r['low']:+.3f}, {r['high']:+.3f}]" if "gap" in r else ""
        out.append(f"| {r['system']} | {number(r['mean'], '.3f')} | {gap} | {r.get('verdict', '')} | {r['pages']} | "
                   f"{r['failed']} | {r['unsupported']} | {number(r['seconds'], '.1f')} |")
    return "\n".join(out)


def report(rows) -> str:
    rows = rows + recommended(rows)
    summary, detail = ["| kind | " + " | ".join(RIVALS) + " | guard |", "|---" * (len(RIVALS) + 2) + "|"], []
    for kind, (main, guard) in TYPES.items():
        found = {r["system"]: r for r in table(rows, *main)}
        second = {r["system"]: r for r in table(rows, *guard)}
        summary.append(f"| {kind} | " + " | ".join(found.get(s, {}).get("verdict", "-") for s in RIVALS) + " | "
                       + ", ".join(f"{s}: {second[s]['verdict']}" for s in RIVALS if "verdict" in second.get(s, {})) + " |")
        for role, (suite, measure) in (("decides", main), ("guard", guard)):
            detail += [f"\n### {kind}: {measure} on {suite} ({role})\n", show(table(rows, suite, measure))]
    detail.append("\n## Every other measure\n")
    used = {pair for pairs in TYPES.values() for pair in pairs}
    measures = dict.fromkeys((r["suite"], m) for r in rows for m in r.get("scores", {}))
    for suite, measure in measures:
        if (suite, measure) not in used:
            detail += [f"\n### {measure} on {suite}\n", show(table(rows, suite, measure))]
    languages = sorted({r["group"] for r in rows if r["suite"] == "indic"})
    if languages:
        systems = sorted({r["system"] for r in rows if r["suite"] == "indic"})
        detail += ["\n### Characters right, by language\n", "| language | " + " | ".join(systems) + " |",
                   "|---" * (len(systems) + 1) + "|"]
        for language in languages:
            cells = []
            for system in systems:
                values = [r["scores"]["characters"] for r in rows
                          if r["suite"] == "indic" and r["group"] == language and r["system"] == system and "scores" in r]
                cells.append(f"{statistics.fmean(values):.3f}" if values else "-")
            detail.append(f"| {language} | " + " | ".join(cells) + " |")
    return "\n".join(["## Verdict for DocStruct against each tool\n", *summary, *detail])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    data = sub.add_parser("data")
    data.add_argument("suites", nargs="+")
    data.add_argument("--limit", type=int)
    go = sub.add_parser("run")
    go.add_argument("system")
    go.add_argument("suites", nargs="+")
    go.add_argument("--limit", type=int)
    go.add_argument("--shard", type=int, default=0)
    go.add_argument("--shards", type=int, default=1)
    go.add_argument("--out", required=True)
    tell = sub.add_parser("report")
    tell.add_argument("files", nargs="+")
    args = ap.parse_args()
    if args.command == "data":
        for suite in args.suites:
            items = samples(suite, args.limit)
            print(f"{suite}: {len(items)} pages of {len({i['doc'] for i in items})} documents", flush=True)
    elif args.command == "run":
        rows = []
        for suite in args.suites:
            rows += run(args.system, suite, args.limit, args.shard, args.shards)
            Path(args.out).write_text(json.dumps(rows), encoding="utf-8")
        lost = [r for r in rows if "error" in r]
        print(f"{args.system}: {len(rows)} pages, {len(lost)} failed", *{r["error"] for r in lost}, sep="\n  ")
    else:
        print(report([r for f in args.files for r in json.loads(Path(f).read_text(encoding="utf-8"))]))


if __name__ == "__main__":
    main()
