"""Financial reports with human questions, made from TAT-DQA.

TAT-DQA (arXiv:2207.11871, CC-BY-4.0) asks about one or two pages cut from an annual report. Its
pages of one report are joined here into one PDF, so that a question must first find its page.
The dataset does not tell the page numbers of the report: pages stand in the order of a hash of
their name, and a table that ran over a cut stays cut. Evidence is what annotators marked, mostly
one row of a table or one sentence.

Kept, before any DocStruct score was computed on this data: reports with 8 or more pages; questions
with all evidence on one page, that do not lean on "the table", and whose evidence is in the text
layer; the first 14 questions a report, by hash. A report is wholly "tune" or wholly "hidden".

    python scripts/fetch_tatdqa.py                    # rebuild gold and manifest
    python scripts/fetch_tatdqa.py --docs docs.json   # only make these PDFs
"""

import argparse
import hashlib
import json
import re
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from corpus_tools import ROOT, RemoteFile, despace, get, page_texts, write_json

HF = "https://huggingface.co/datasets/next-tat/TAT-DQA/resolve/bc46208b22f0bfe47152c98fd0938d238ce868c2/"
GOLD = {"train": "tatdqa_dataset_train.json", "dev": "tatdqa_dataset_dev.json", "test": "tatdqa_dataset_test_gold.json"}
OUT = ROOT / "data" / "tatdqa"
MANIFEST = ROOT / "reports" / "tatdqa_manifest.json"
MIN_PAGES, QUESTIONS = 8, 14


def rank(name):
    return hashlib.sha256(f"tatdqa{name}".encode()).hexdigest()


def read_members(names):
    """{(split, member): bytes}; each thread has its own handle on the archive."""
    def part(job):
        split, members = job
        with zipfile.ZipFile(RemoteFile(f"{HF}tatdqa_docs_{split}.zip")) as archive:
            return {(split, m): archive.read(f"{split}/{m}") for m in members}
    jobs = []
    for split in GOLD:
        mine = [m for s, m in names if s == split]
        jobs += [(split, mine[i::8]) for i in range(8) if mine[i::8]]
    out = {}
    with ThreadPoolExecutor(8) as pool:
        for found in pool.map(part, jobs):
            out.update(found)
    return out


def join(sources, data, path):
    """One PDF of the reports' pieces. Returns the first page of each piece."""
    import pypdfium2

    joined, starts = pypdfium2.PdfDocument.new(), {}
    for split, uid in sources:
        starts[uid] = len(joined)
        piece = pypdfium2.PdfDocument(data[split, f"{uid}.pdf"])
        joined.import_pages(piece)
        piece.close()
    path.parent.mkdir(parents=True, exist_ok=True)
    joined.save(str(path))
    joined.close()
    return starts


def build(limit):
    reports = defaultdict(list)
    for split, name in GOLD.items():
        for d in json.loads(get(HF + name)):
            reports[d["doc"]["source"]].append((split, d["doc"]["uid"], d["questions"]))
    names = sorted((n for n, p in reports.items() if len(p) >= MIN_PAGES), key=rank)[:limit or None]
    pieces = {n: sorted(reports[n], key=lambda p: rank(p[1])) for n in names}
    data = read_members([(s, f"{u}.{kind}") for p in pieces.values() for s, u, _ in p for kind in ("pdf", "json")])
    gold, manifest, dropped = [], [], defaultdict(int)
    for name in sorted(names):
        path = OUT / name
        starts = join([(s, u) for s, u, _ in pieces[name]], data, path)
        texts = [despace(t) for t in page_texts(path)]
        found = []
        for split, uid, questions in pieces[name]:
            blocks = {b["uuid"]: (n, b["text"]) for n, page in enumerate(json.loads(data[split, f"{uid}.json"])["pages"])
                      for b in page["blocks"]}
            for q in questions:
                marked = list(dict.fromkeys(blocks[u] for m in q["block_mapping"] for u in m if u in blocks))
                pages = {n for n, _ in marked}
                if len(pages) != 1:
                    dropped["evidence on no page or several"] += 1
                    continue
                if re.search(r"\b(the|this|above) table\b", q["question"], re.IGNORECASE):
                    dropped["leans on the table"] += 1
                    continue
                page = starts[uid] + pages.pop()
                if page >= len(texts) or not all(despace(t)[:40] in texts[page] for _, t in marked):
                    dropped["not in the text layer"] += 1
                    continue
                found.append({
                    "question": q["question"], "answer_span": "\n".join(t for _, t in marked), "source_doc": name,
                    "source_chunk_id": q["uid"], "page_num": page, "section_path": "", "question_type": q["answer_type"],
                    "split": "tune" if int(rank(name)[:8], 16) % 2 else "hidden",
                })
        if not found:
            continue
        gold += sorted(found, key=lambda g: rank(g["source_chunk_id"]))[:QUESTIONS]
        manifest.append({"file": name, "pages": len(texts), "sources": [[s, u] for s, u, _ in pieces[name]]})
    write_json(ROOT / "data" / "qa" / "tatdqa.json", gold)
    write_json(MANIFEST, manifest)
    print(len(manifest), "reports", sum(m["pages"] for m in manifest), "pages", len(gold), "questions",
          sum(g["split"] == "hidden" for g in gold), "hidden; dropped", dict(dropped))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", help="JSON list of reports of the manifest to make; leaves the gold alone")
    ap.add_argument("--limit", type=int, default=0, help="only the first N reports of a rebuild")
    args = ap.parse_args()
    if not args.docs:
        return build(args.limit)
    known = {m["file"]: m for m in json.loads(MANIFEST.read_text(encoding="utf-8"))}
    for name in json.loads(Path(args.docs).read_text(encoding="utf-8")):
        sources = [tuple(s) for s in known[name]["sources"]]
        if not (OUT / name).exists():
            join(sources, read_members([(s, f"{u}.pdf") for s, u in sources]), OUT / name)


if __name__ == "__main__":
    main()
