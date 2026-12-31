"""Compare chunker rankings with and without evidence markup (`rescore_markup.py` output).

Documents are the unit of resampling, because questions on one PDF are not independent.

`words` is a second, looser cleaning added after reading trial cases: it also drops
punctuation, because Docling writes "BLEU = 67.73." and PDFs print "69.20∗". It was
chosen after seeing chunker output, so it is a sensitivity check and `both` stays the
main result. It is computed here, from the chunk text the run saved.

    python scripts/markup_report.py --dir reports/markup --out reports/markup/summary.md
"""

import argparse
import glob
import gzip
import itertools
import json
import random
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from docstruct import config  # noqa: E402
from docstruct.eval.markup import strip_markup  # noqa: E402

VARIANTS = ("raw", "gold", "both", "words")
_WORD = re.compile(r"\d+(?:[.,]\d+)*|[^\W\d_]+")
BOOTSTRAP = 2000


def reciprocal_rank(flags):
    return next((1 / (i + 1) for i, f in enumerate(flags) if f), 0.0)


def kendall(a, b):
    """Tau-a over two score lists in the same tool order."""
    pairs = list(itertools.combinations(range(len(a)), 2))
    return sum(np.sign((a[i] - a[j]) * (b[i] - b[j])) for i, j in pairs) / len(pairs)


def words(text):
    return _WORD.findall(unicodedata.normalize("NFKC", strip_markup(text)).lower())


def add_words_variant(run, gold):
    """Score the saved chunks on words and numbers only, same thresholds as the rules."""
    bags = {(d, i): set(words(c["text"])) for d, kept in run["chunks"].items() for i, c in kept.items()}
    for row in run["rows"]:
        want = words(gold[row["id"]])
        target, kept = set(want), run["chunks"][row["doc"]]
        far = [i for i, c in kept.items() if min(abs(p - row["page_num"]) for p in c["pages"]) > 1]
        wrong = random.Random(row["question"]).sample(far, min(5, len(far)))
        for side, ids in (("hits", map(str, row["top"])), ("wrong", wrong)):
            got = [bags[row["doc"], i] for i in ids]
            row[side]["span_words"] = [int(sum(w in g for w in want) / max(len(want), 1)
                                           >= config.RELEVANCE_MIN_OVERLAP) for g in got]
            row[side]["region_words"] = [int(len(target & g) / max(min(len(target), len(g)), 1)
                                             >= config.RELEVANCE_REGION_MIN_OVERLAP) for g in got]


def load(folder, gold):
    rows, errors, stats = defaultdict(dict), {}, defaultdict(list)
    for path in sorted(glob.glob(f"{folder}/**/*.json.gz", recursive=True)):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            run = json.load(fh)
        add_words_variant(run, gold)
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

    qa = json.loads((ROOT / args.qa).read_text(encoding="utf-8"))
    kind = {r["source_chunk_id"]: r["evidence_source"] for r in qa}
    rows, errors, stats = load(args.dir, {r["source_chunk_id"]: r["answer_span"] for r in qa})
    tools = sorted(rows)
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
                "|---" * 10 + "|"]
        keys = ["page"] + [f"{r}_{v}" for r in ("span", "region") for v in VARIANTS]
        mrr = {k: score(k, reciprocal_rank) for k in keys}
        place = {k: (-mrr[k][0]).argsort().argsort() + 1 for k in keys}
        for i, tool in enumerate(tools):
            out.append(f"| {tool} | " + " | ".join(
                f"{mrr[k][0][i]:.3f} ({place[k][i]})" for k in keys) + " |")
        out.append("")
        for rule, variant in itertools.product(("span", "region"), ("both", "words")):
            (a, reps_a), (b, reps_b) = mrr[f"{rule}_raw"], mrr[f"{rule}_{variant}"]
            flips = []
            for i, j in itertools.combinations(range(len(tools)), 2):
                if (a[i] - a[j]) * (b[i] - b[j]) < 0:
                    # How often the documents support the order in each scoring.
                    before = np.mean((reps_a[:, i] - reps_a[:, j]) * (a[i] - a[j]) > 0)
                    after = np.mean((reps_b[:, i] - reps_b[:, j]) * (b[i] - b[j]) > 0)
                    flips.append(f"{tools[i]}/{tools[j]} ({before:.0%} then {after:.0%})")
            taus = [kendall(x, y) for x, y in zip(reps_a, reps_b)]
            lo, hi = np.percentile(taus, [2.5, 97.5])
            out.append(f"- **{rule}**: raw against {variant}, Kendall tau {kendall(a, b):.2f} "
                       f"[{lo:.2f}, {hi:.2f}]; {len(flips)} of "
                       f"{len(tools) * (len(tools) - 1) // 2} pairs swap: {', '.join(flips) or 'none'}")
        page = mrr["page"][0]
        out.append("- tau with the page rule: " + ", ".join(
            f"{k} {kendall(page, mrr[k][0]):.2f}" for k in keys[1:]))

        out += ["", "Found in the top 5, mean over chunkers, and how often one rule disagrees:", "",
                "| variant | page | span | region | any two rules disagree | only page says found "
                "| wrong page: span | wrong page: region |", "|---" * 8 + "|"]
        per_tool = ["", "Only the page rule says found, per chunker:", "",
                    "| chunker | " + " | ".join(VARIANTS) + " |", "|---" * 5 + "|"]
        gaps = defaultdict(list)
        for v in VARIANTS:
            cells = []
            for tool in tools:
                r = [rows[tool][q] for q in qs]
                p, sp, rg = (np.array([any(x["hits"][k]) for x in r])
                             for k in ("page", f"span_{v}", f"region_{v}"))
                only = (p & ~sp & ~rg).mean()
                gaps[tool].append(only)
                cells.append([p.mean(), sp.mean(), rg.mean(), ((p != sp) | (sp != rg)).mean(), only]
                             + [np.mean([f for x in r for f in x["wrong"][f"{k}_{v}"]] or [0])
                                for k in ("span", "region")])
            out.append(f"| {v} | " + " | ".join(f"{c:.1%}" for c in np.mean(cells, 0)) + " |")
        out += per_tool + [f"| {t} | " + " | ".join(f"{c:.1%}" for c in gaps[t]) + " |" for t in tools]

    out += ["", "## Chunk sizes", "", "| chunker | chunks | words per chunk |", "|---|---|---|"]
    for tool in tools:
        n = sum(s["chunks"] for s in stats[tool])
        out.append(f"| {tool} | {n} | {sum(s['words'] for s in stats[tool]) / n:.0f} |")
    text = "\n".join(out) + "\n"
    Path(args.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
