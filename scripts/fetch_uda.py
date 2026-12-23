"""Fetch a multi-page-evidence subset of UDA-QA (arXiv papers and annual reports).

UDA-QA (arXiv:2406.15187, NeurIPS 2024, CC-BY-SA-4.0) pairs whole PDFs with human QA
from Qasper and FinQA, each answer backed by quoted evidence text. The PDFs keep their
authors' own licences: never commit them or upload them as artifacts.

Selection, fixed before any DocStruct score was computed on this data:

papers    A question keeps the first annotator who marked evidence. It is dropped if that
          evidence includes a figure or table reference, or if any highlighted sentence
          cannot be found in the PDF. A paper enters if at least one of its questions
          then has evidence on 2+ pages, and brings all its usable questions.
reports   The first --reports filings by SHA-256 of the name that have a usable question.
          Only questions whose evidence is all quoted text: FinQA rewrites table evidence
          into template sentences that are not in the PDF. FinQA evidence is always on one
          page, so this slice is a control for long documents, not a cross-page test.
both      Text layer on 80% of pages, and not a document already in OHR-Bench or
          FinanceBench (compared by content).

    python scripts/fetch_uda.py                    # rebuild gold (852 MB; needs the other two corpora)
    python scripts/fetch_uda.py --docs docs.json   # only download these committed documents
    python scripts/fetch_uda.py --limit 1          # only download the first committed document
"""

import argparse
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

from corpus_tools import (
    ROOT, SAME_DOCUMENT, Locator, RemoteFile, fetch_from_manifest, get, has_text_layer,
    overlap, page_texts, sha256, shingles, write_json,
)

CORPUS = "uda"
REVISION = "d4367103fe8fe86b3bb76c66be8eafc4fb4117b2"
HF = f"https://huggingface.co/datasets/qinchuanhui/UDA-QA/resolve/{REVISION}"
PDF_DIR = ROOT / "data" / CORPUS
CACHE = PDF_DIR / "_download"
LICENSE = {"papers": "QA CC-BY-SA-4.0; PDF under its arXiv licence, do not redistribute",
           "reports": "QA CC-BY-SA-4.0; PDF is a company filing, do not redistribute"}
# Shorter quotes match by accident: "we use BERT" is on every page of some papers.
MIN_QUOTE_CHARS = 25


def cached(name, url):
    dest = CACHE / name
    if not dest.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(get(url))
    return dest


def paper_evidence(question):
    """[(sentence, paragraph)] of the first annotator with evidence, or None."""
    for ann in question["evidence"]:
        if not ann["raw_evidence"]:
            continue
        quotes = ann["highlighted_evidence"]
        if not quotes or any("FLOAT SELECTED" in t for t in ann["raw_evidence"] + quotes):
            return None
        return [(clean_paper(q), clean_paper(next((p for p in ann["raw_evidence"] if q.strip() in p), "")))
                for q in dict.fromkeys(quotes)]
    return None


def clean_paper(text):
    """Drop Qasper's stand-ins for citations, references and formulas."""
    return " ".join(re.sub(r"\b(BIBREF|TABREF|FIGREF|SECREF|EQREF|INLINEFORM|DISPLAYFORM|UID)\d+\b", " ", text).split())


def report_evidence(question):
    """[(sentence, "")] when all evidence is quoted text, or None."""
    if not question["evidence"] or any(not k.startswith("text_") for k in question["evidence"]):
        return None
    return [(clean_report(t), "") for t in question["evidence"].values()]


def clean_report(text):
    """Undo FinQA's tokenizer: doubled percentages, lost apostrophes, spaced symbols."""
    text = re.sub(r"\(\s*[\d.,]+\s*%?\s*\)\s*(?=\(\s*[\d.,]+\s*%)", "", text)
    text = re.sub(r"([\d.,]+\s?%)\s*\(\s*[\d.,]+\s*%\s*\)", r"\1", text)
    text = re.sub(r"\s2019(s|t|re|ve|ll)?\b(?=\s)", r"'\1", text) if " 2019s " in text else text
    text = re.sub(r"\$ (?=\d)", "$", text)
    text = re.sub(r"\s+([,.;:)])", r"\1", text)
    return re.sub(r"\(\s+", "(", text).strip()


def rows_for(doc, questions, evidence_of, pages, kind):
    """Gold rows of a document's usable questions, one per quoted passage."""
    find = Locator(pages)
    out, dropped = [], {"no usable evidence": 0, "not found in the PDF": 0}
    for q in questions:
        evidence = evidence_of(q)
        if not evidence or any(len(s) < MIN_QUOTE_CHARS for s, _ in evidence):
            dropped["no usable evidence"] += 1
            continue
        found = [find.page(s, p) for s, p in evidence]
        if None in found:
            dropped["not found in the PDF"] += 1
            continue
        out += [{"question": q["question"], "answer_span": s, "source_doc": f"{doc}.pdf",
                 "source_chunk_id": q["q_uid"], "page_num": page, "section_path": "", "domain": kind}
                for (s, _), page in zip(evidence, found)]
    return out, dropped


def multipage(rows):
    pages = {}
    for r in rows:
        pages.setdefault(r["source_chunk_id"], set()).add(r["page_num"])
    return sum(len(p) > 1 for p in pages.values())


def build(n_reports):
    known = {}
    for corpus in ("ohrbench", "financebench"):
        for path in sorted((ROOT / "data" / corpus).glob("*.pdf")):
            known[f"{corpus}/{path.name}"] = shingles(page_texts(path))
    if len(known) < 179:
        raise SystemExit("fetch ohrbench and financebench first: they are needed to exclude shared documents")

    gold, manifest, skipped, totals = [], [], {}, {}

    def add(kind, name, data, questions, evidence_of, need_multipage):
        path = PDF_DIR / f"{name}.pdf"
        path.write_bytes(data)
        reason = rows = None
        try:
            pages = page_texts(path)
        except Exception as err:
            reason = type(err).__name__
        else:
            if not has_text_layer(pages):
                reason = "no text layer"
            else:
                rows, dropped = rows_for(name, questions, evidence_of, pages, kind)
                for k, v in dropped.items():
                    totals[f"{kind}: {k}"] = totals.get(f"{kind}: {k}", 0) + v
                if not rows:
                    reason = "no usable question"
                elif need_multipage and not multipage(rows):
                    reason = "no multi-page question"
                else:
                    mine = shingles(pages)
                    twin = next((k for k, v in known.items() if overlap(mine, v) >= SAME_DOCUMENT), None)
                    reason = f"same document as {twin}" if twin else None
        if reason:
            path.unlink()
            skipped[f"{kind}/{name}"] = reason
            return False
        gold.extend(rows)
        manifest.append({"file": path.name, "kind": kind, "pages": len(pages), "sha256": sha256(path),
                         "source": f"{HF}/src_doc_files/{SOURCE[kind]}_docs.zip", "license": LICENSE[kind]})
        return True

    PDF_DIR.mkdir(parents=True, exist_ok=True)
    papers = json.loads(cached("paper_text_qa.json", f"{HF}/extended_qa_info/paper_text_qa.json").read_text(encoding="utf-8"))
    with zipfile.ZipFile(cached("paper_docs.zip", f"{HF}/src_doc_files/paper_docs.zip")) as z:
        for name in sorted(papers):
            add("papers", name, z.read(f"paper_docs/{name}.pdf"), papers[name], paper_evidence, True)

    reports = json.loads(cached("fin_qa.json", f"{HF}/extended_qa_info/fin_qa.json").read_text(encoding="utf-8"))
    archive = remote("reports")
    kept = 0
    for name in sorted(reports, key=lambda n: hashlib.sha256(n.encode()).hexdigest()):
        if kept == n_reports:
            break
        if any(report_evidence(q) for q in reports[name]):
            kept += add("reports", name, archive.read(f"fin_docs/{name}.pdf"), reports[name], report_evidence, False)

    write_json(ROOT / "data" / "qa" / f"{CORPUS}.json", gold)
    write_json(ROOT / "reports" / f"{CORPUS}_manifest.json", manifest)
    print("dropped questions:", totals)
    reasons = {}
    for r in skipped.values():
        reasons[r] = reasons.get(r, 0) + 1
    print("skipped documents:", reasons)
    for kind in LICENSE:
        rows = [g for g in gold if g["domain"] == kind]
        docs = [m for m in manifest if m["kind"] == kind]
        print(f"{kind}: {len(docs)} docs, {sum(m['pages'] for m in docs)} pages, {len(rows)} rows, "
              f"{len({g['source_chunk_id'] for g in rows})} questions, {multipage(rows)} with evidence on 2+ pages")


SOURCE = {"papers": "paper", "reports": "fin"}
_archives = {}


def remote(kind):
    if kind not in _archives:
        url = f"{HF}/src_doc_files/{SOURCE[kind]}_docs.zip"
        _archives[kind] = zipfile.ZipFile(io.BufferedReader(RemoteFile(url), 1 << 20))
    return _archives[kind]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", help="JSON list of committed documents to download; leaves the gold alone")
    ap.add_argument("--limit", type=int, default=0, help="download only the first N committed documents")
    ap.add_argument("--reports", type=int, default=20, help="annual reports in a rebuild")
    args = ap.parse_args()
    if not (args.docs or args.limit):
        return build(args.reports)
    if args.docs:
        docs = json.loads(Path(args.docs).read_text(encoding="utf-8"))
    else:
        docs = [m["file"] for m in json.loads((ROOT / "reports" / f"{CORPUS}_manifest.json").read_text(encoding="utf-8"))][: args.limit]
    fetch_from_manifest(CORPUS, lambda m: remote(m["kind"]).read(f"{SOURCE[m['kind']]}_docs/{m['file']}"), docs)


if __name__ == "__main__":
    main()
