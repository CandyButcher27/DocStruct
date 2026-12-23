"""Fetch the reading-order tests of olmOCR-bench (arXiv:2502.18443, ODC-BY-1.0).

Single multi-column pages, each with short passages that must come out in a given order.
The tests were drafted by a language model and each one was checked by a person (the
`checked` field), so say that when quoting a score. Scans and pages whose text is an
invisible OCR layer are left out: they are not DocStruct inputs.

    python scripts/fetch_olmocr_order.py --limit 3
    python scripts/fetch_olmocr_order.py            # 231 pages, 64 MB
    python scripts/score_order.py
"""

import argparse
import json
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

from corpus_tools import MIN_CHARS_PER_PAGE, ROOT, get, sha256, write_json

REVISION = "54a96a6fb6a2bd3b297e59869491db4d3625b711"
HF = f"https://huggingface.co/datasets/allenai/olmOCR-bench/resolve/{REVISION}/bench_data"
PDF_DIR = ROOT / "data" / "olmocr_order"


def born_digital(path):
    """Enough text on the page, and most of its text objects are drawn visibly."""
    import pypdfium2
    import pypdfium2.raw as raw

    pdf = pypdfium2.PdfDocument(str(path))
    try:
        page = pdf[0]
        modes = [raw.FPDFTextObj_GetTextRenderMode(o.raw)
                 for o in page.get_objects(filter=[raw.FPDF_PAGEOBJ_TEXT], max_depth=5)]
        chars = page.get_textpage().count_chars()
        return chars >= MIN_CHARS_PER_PAGE and modes.count(raw.FPDF_TEXTRENDERMODE_INVISIBLE) < len(modes) / 2
    finally:
        pdf.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only look at the first N pages")
    args = ap.parse_args()

    tests = [json.loads(line) for line in get(f"{HF}/multi_column.jsonl").decode("utf-8").splitlines() if line.strip()]
    tests = [t for t in tests if t["type"] == "order"]
    names = sorted({t["pdf"] for t in tests})[: args.limit or None]
    PDF_DIR.mkdir(parents=True, exist_ok=True)

    def download(name):
        dest = PDF_DIR / name.split("/")[-1]
        if not dest.exists():
            dest.write_bytes(get(f"{HF}/pdfs/{urllib.parse.quote(name)}"))
        return name, dest

    with ThreadPoolExecutor(8) as pool:
        files = dict(pool.map(download, names))
    kept = {name: dest for name, dest in files.items() if born_digital(dest)}
    gold = [{"pdf": kept[t["pdf"]].name, "id": t["id"], "before": t["before"], "after": t["after"],
             "max_diffs": t["max_diffs"]} for t in tests if t["pdf"] in kept]
    write_json(PDF_DIR / "tests.json", gold)
    write_json(PDF_DIR / "manifest.json", [
        {"file": d.name, "sha256": sha256(d), "source": f"{HF}/pdfs/{n}", "license": "ODC-BY-1.0"}
        for n, d in kept.items()])
    print(f"{len(kept)} of {len(names)} pages are born-digital, {len(gold)} order tests -> {PDF_DIR}")


if __name__ == "__main__":
    main()
