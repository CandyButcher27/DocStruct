"""Small paid test: which "found the evidence" rule matches a correct LLM answer?

Fixed before any answer was seen (2026-12-29):

* A case is one question with one chunker's first 2,000 words of retrieved text, the last
  passage cut at the limit. Rules run on the text the model reads, markup stripped.
* Cases are drawn per outcome and per evidence kind (table, text), so rare outcomes are
  measured. Results are weighted back to all cases of the eight chunkers.
* Controls: the gold evidence alone, and no text at all.
* Main result: for each rule, how often "found" agrees with "answered correctly", for tables
  and for text, with 95% intervals from resampling documents.
* Yes/no and exact matches are graded by code. The same model grades the rest, blind to the
  chunker and the rules. A list of graded answers is written for a person to check.

Nothing is sent without ``--paid``. Calls and dollars are capped, and the run stops at a cap.

    python scripts/answer_test.py --dir runs            # plan and estimate only
    python scripts/answer_test.py --dir runs --paid     # needs DEEPINFRA_API_KEY
"""

import argparse
import glob
import gzip
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from docstruct.eval.markup import strip_markup  # noqa: E402
from docstruct.eval.relevance import is_relevant, is_relevant_region  # noqa: E402

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
URL = "https://api.deepinfra.com/v1/openai/chat/completions"
PRICE_IN, PRICE_OUT = 0.098e-6, 0.294e-6   # dollars per token, deepinfra.com/pricing, 2026-12-29
BUDGET = 2000
PER_CELL = 50
CONTROLS = 50                              # per control and evidence kind
MAX_CALLS, MAX_DOLLARS = 1800, 1.00
OUTCOMES = ("all", "page_only", "page_and_one", "text_only", "none")
RULES = ("page", "span", "region")

READ = ("Answer the question using only the passages. Reply with the answer alone, in as few words "
        "as possible. If the passages do not contain the answer, reply exactly: NOT FOUND")
RECALL = ("Answer the question from memory. Reply with the answer alone, in as few words as "
          "possible. If you do not know, reply exactly: NOT FOUND")
GRADE = ("Compare an answer with the reference answer to the same question. It is correct if it "
         "states the same facts and values; wording, rounding shown in the reference, units written "
         "differently and extra correct detail do not matter. Reply with one word: CORRECT or WRONG")


def outcome(page, span, region):
    if page:
        return "all" if span and region else "page_and_one" if span or region else "page_only"
    return "text_only" if span or region else "none"


def cut(texts, words, budget=BUDGET):
    """Passages in rank order up to ``budget`` words, the last one cut to the share that fits."""
    kept, left = [], budget
    for text, n in zip(texts, words):
        if left <= 0:
            break
        if n > left:
            parts = text.split()
            text = " ".join(parts[: max(1, len(parts) * left // n)])
        kept.append(text)
        left -= n
    return kept


def quick_grade(answer, gold):
    """True or False when code can tell, None when the model has to grade."""
    a, g = (re.sub(r"[\s,$.]+", " ", strip_markup(x)).strip().lower() for x in (answer, gold))
    if a.startswith("not found") or not a:
        return False
    if a == g:
        return True
    if g in ("yes", "no") and a.split()[0] in ("yes", "no"):
        return a.split()[0] == g
    return None


def load_cases(folder, qa):
    """Every (chunker, question) case with its outcome, and the chunk texts to build prompts."""
    chunks, cases = {}, []
    for path in glob.glob(f"{folder}/**/all_chunks_*.jsonl.gz", recursive=True):
        tool = re.match(r"all_chunks_(.+)_\d+\.jsonl", Path(path).name).group(1)
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                item = json.loads(line)
                chunks[tool, item["doc"]] = item["chunks"]
    for path in sorted(glob.glob(f"{folder}/**/*.json.gz", recursive=True)):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            run = json.load(fh)
        for row in run["rows"]:
            kind = qa[row["id"]]["evidence_source"]
            if kind not in ("table", "text"):
                continue
            pool = chunks[run["tool"], row["doc"]]
            left, found = BUDGET, dict.fromkeys(RULES, False)
            for rank, i in enumerate(row["ranked"]):
                n = max(pool[i]["words"], 1)
                if left <= 0:
                    break
                found["page"] |= bool(row["ranked_hits"]["page"][rank])
                if n <= left:
                    for r in ("span", "region"):
                        found[r] |= bool(row["ranked_hits"][f"{r}_both"][rank])
                else:
                    part = strip_markup(cut([pool[i]["text"]], [n], left)[0])
                    gold = strip_markup(qa[row["id"]]["answer_span"])
                    found["span"] |= is_relevant(part, gold)
                    found["region"] |= is_relevant_region(part, gold)
                left -= n
            cases.append({"tool": run["tool"], "doc": row["doc"], "id": row["id"], "kind": kind,
                          "ranked": row["ranked"], **found, "outcome": outcome(*found.values())})
    return cases, chunks


def sample(cases, qa, seed=20261229):
    rng = random.Random(seed)
    cells, picked, plan = defaultdict(list), [], {}
    for case in sorted(cases, key=lambda c: (c["tool"], c["id"])):
        cells[case["kind"], case["outcome"]].append(case)
    for kind in ("table", "text"):
        for name in OUTCOMES:
            cell = cells[kind, name]
            take = rng.sample(cell, min(PER_CELL, len(cell)))
            plan[f"{kind} {name}"] = (len(cell), len(take))
            picked += [{**c, "arm": "retrieved", "weight": len(cell) / len(take)} for c in take]
        ids = sorted(q for q, r in qa.items() if r["evidence_source"] == kind)
        for arm in ("gold", "nothing"):
            picked += [{"arm": arm, "kind": kind, "id": q, "doc": qa[q]["source_doc"], "weight": 1.0}
                       for q in rng.sample(ids, CONTROLS)]
    rng.shuffle(picked)
    return picked, plan


def prompt(case, qa, chunks):
    q = qa[case["id"]]
    if case["arm"] == "nothing":
        return RECALL, f"Question: {q['question']}"
    if case["arm"] == "gold":
        texts = [q["answer_span"]]
    else:
        pool = [chunks[case["tool"], case["doc"]][i] for i in case["ranked"]]
        texts = cut([c["text"] for c in pool], [max(c["words"], 1) for c in pool])
    body = "\n\n".join(f"[Passage {i}]\n{t}" for i, t in enumerate(texts, 1))
    return READ, f"{body}\n\nQuestion: {q['question']}"


class Cap(RuntimeError):
    pass


class Client:
    """Counts every attempt before it is sent, so a retry can not slip past the cap."""

    def __init__(self, key):
        self.key, self.lock = key, threading.Lock()
        self.calls, self.tokens_in, self.tokens_out = 0, 0, 0

    @property
    def dollars(self):
        return self.tokens_in * PRICE_IN + self.tokens_out * PRICE_OUT

    def ask(self, system, user, max_tokens):
        body = json.dumps({"model": MODEL, "temperature": 0, "max_tokens": max_tokens,
                           "reasoning_effort": "none",
                           "messages": [{"role": "system", "content": system},
                                        {"role": "user", "content": user}]}).encode()
        for attempt in range(4):
            with self.lock:
                if self.calls >= MAX_CALLS or self.dollars >= MAX_DOLLARS:
                    raise Cap(f"stopped at {self.calls} calls, ${self.dollars:.3f}")
                self.calls += 1
            req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
            req.add_unredirected_header("Authorization", f"Bearer {self.key}")
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    out = json.load(resp)
                with self.lock:
                    self.tokens_in += out["usage"]["prompt_tokens"]
                    self.tokens_out += out["usage"]["completion_tokens"]
                return (out["choices"][0]["message"]["content"] or "").strip()
            except urllib.error.HTTPError as err:
                if err.code not in (429, 500, 502, 503, 504) or attempt == 3:
                    raise
            except (urllib.error.URLError, TimeoutError):
                if attempt == 3:
                    raise
            time.sleep(3 * 2 ** attempt)


def run_case(case, client, qa, chunks):
    q = qa[case["id"]]
    system, user = prompt(case, qa, chunks)
    answer = client.ask(system, user, 200)
    correct, by = quick_grade(answer, q["answer"]), "code"
    if correct is None:
        verdict = client.ask(GRADE, f"Question: {q['question']}\nReference answer: {q['answer']}\n"
                                    f"Answer: {answer}", 5)
        correct, by = verdict.upper().startswith("CORRECT"), "model"
    keep = {k: v for k, v in case.items() if k != "ranked"}
    return {**keep, "answer": answer, "gold": q["answer"], "question": q["question"],
            "correct": bool(correct), "graded_by": by}


def report(rows, plan, client, errors):
    out = ["# Which rule matches a correct answer?", "",
           f"Model {MODEL}, thinking off, temperature 0. {client.calls} calls, "
           f"{client.tokens_in:,} input and {client.tokens_out:,} output tokens, "
           f"${client.dollars:.3f}. {errors} cases failed.", "",
           "| evidence | outcome | all cases | asked | answered correctly |", "|---|---|---|---|---|"]
    groups = defaultdict(list)
    for r in rows:
        groups[r["kind"], r["outcome"] if r["arm"] == "retrieved" else r["arm"]].append(r["correct"])
    for kind in ("table", "text"):
        for name in OUTCOMES + ("gold", "nothing"):
            got = groups[kind, name]
            total = plan.get(f"{kind} {name}", ("control",))[0]
            out.append(f"| {kind} | {name} | {total} | {len(got)} | "
                       f"{np.mean(got):.0%} |" if got else f"| {kind} | {name} | {total} | 0 | |")
    out += ["", "Weighted to all cases. `agree`: the rule says found and the answer is correct, or "
                "neither. 95% intervals resample documents.", "",
            "| evidence | rule | agree | correct when found | correct when not found |",
            "|---|---|---|---|---|"]
    rng = np.random.default_rng(0)
    for kind in ("table", "text"):
        part = [r for r in rows if r["arm"] == "retrieved" and r["kind"] == kind]
        docs = sorted({r["doc"] for r in part})
        at = np.array([docs.index(r["doc"]) for r in part])
        right = np.array([r["correct"] for r in part], float)
        base = np.array([r["weight"] for r in part])
        draws = [np.ones(len(docs))] + [np.bincount(rng.integers(0, len(docs), len(docs)),
                                                    minlength=len(docs)) for _ in range(2000)]
        stats = {}
        for rule in RULES:
            hit = np.array([r[rule] for r in part], float)
            vals = []
            for d in draws:
                w = base * d[at]
                vals.append([(w * (hit == right)).sum() / max(w.sum(), 1e-9),
                             (w * hit * right).sum() / max((w * hit).sum(), 1e-9),
                             (w * (1 - hit) * right).sum() / max((w * (1 - hit)).sum(), 1e-9)])
            stats[rule] = np.array(vals)
            lo, hi = np.percentile(stats[rule][1:], [2.5, 97.5], axis=0)
            out.append(f"| {kind} | {rule} | " + " | ".join(
                f"{stats[rule][0][i]:.0%} [{lo[i]:.0%}, {hi[i]:.0%}]" for i in range(3)) + " |")
        for rule in ("span", "region"):
            diff = stats[rule][:, 0] - stats["page"][:, 0]
            lo, hi = np.percentile(diff[1:], [2.5, 97.5])
            out.append(f"| {kind} | {rule} minus page | {diff[0]:+.1%} [{lo:+.1%}, {hi:+.1%}] | | |")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--qa", default="data/qa/ohrbench.json")
    ap.add_argument("--out", default="out")
    ap.add_argument("--paid", action="store_true")
    args = ap.parse_args()

    qa = {r["source_chunk_id"]: r for r in json.loads((ROOT / args.qa).read_text(encoding="utf-8"))}
    cases, chunks = load_cases(args.dir, qa)
    picked, plan = sample(cases, qa)
    # Numbers take about one token for every two characters, prose one for every four.
    tokens = sum(len("".join(prompt(c, qa, chunks))) / 2.5 for c in picked) + 300 * len(picked)
    print(f"{len(cases)} cases, {len(picked)} picked, by arm {dict(Counter(c['arm'] for c in picked))}")
    for cell, (total, take) in plan.items():
        print(f"  {cell}: {take} of {total}")
    print(f"estimate: at most {2 * len(picked)} calls before retries, about {tokens:,.0f} input tokens, "
          f"${tokens * PRICE_IN + 205 * len(picked) * PRICE_OUT:.2f}; "
          f"caps {MAX_CALLS} calls, ${MAX_DOLLARS:.2f}")
    if not args.paid:
        return 0

    client, rows, failed = Client(os.environ["DEEPINFRA_API_KEY"]), [], []

    def one(case):
        try:
            rows.append(run_case(case, client, qa, chunks))
        except Exception as err:  # noqa: BLE001 - keep every answer already paid for
            failed.append(f"{case['arm']} {case['id']}: {type(err).__name__} {err}")

    one(picked[0])
    if failed:          # A wrong key or model name stops here, after one case.
        print(failed[0])
        return 1
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(one, picked[1:]))
    rows.sort(key=lambda r: (r["arm"], r["kind"], r["id"], r.get("tool", "")))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "answers.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    model_graded = [r for r in rows if r["graded_by"] == "model"]
    check = random.Random(1).sample(model_graded, min(40, len(model_graded)))
    (out / "check_by_eye.md").write_text(
        "| question | reference | answer | graded | right? |\n|---|---|---|---|---|\n" + "".join(
            "| " + " | ".join(str(x).replace("|", "/").replace("\n", " ") for x in (
                r["question"], r["gold"], r["answer"], "correct" if r["correct"] else "wrong")) + " | |\n"
            for r in check), encoding="utf-8")
    text = report(rows, plan, client, len(failed))
    (out / "answers.md").write_text(text, encoding="utf-8")
    print(text)
    print("\n".join(failed[:20]))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
