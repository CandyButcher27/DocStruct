"""Table crops for tuning and a new hidden set, with the words PaddleOCR reads on them.

Each item keeps its OCR answers, so that the code after OCR can be tried without the engine.
"""
import json, pickle, re, sys
from dataclasses import asdict
from multiprocessing import Pool

import compare_data as c
import corpora
from PIL import Image


def items(which):
    for name in ("fintabnet", "pubtabnet"):
        entry = corpora.REGISTRY[name]

        def key(row):
            return ("merged cells" if any("span=" in t for t in row["html"]) else "plain grid", row["filename"])

        columns = ["html", "cells", "image"]
        if which == "tune":
            rows = corpora._parquet_rows(entry, ["filename", "html"], key, columns, 40, 0)
        else:  # the first 40 of this ranking were scored in Stage 51
            seen = {i for _, i, _ in c._rows(entry, ["filename", "html"], key, ["filename"], 40, 40)}
            rows = [r for r in c._rows(entry, ["filename", "html"], key, columns, 40, 90) if r[1] not in seen]
        for group, ident, row in rows:
            crop = c.picture(row["image"]["bytes"])
            page = Image.new("RGB", (crop.width * 3 + 200, max(crop.height * 3 + 200, 1100)), "white")
            page.paste(crop.resize((crop.width * 3, crop.height * 3), Image.LANCZOS), (100, 100))
            yield {"suite": "tables_crops", "id": f"{name}/{ident}", "group": f"{name} {group}",
                   "doc": re.split(r"_\d+(_\d+)?\.png|_page_", ident)[0], "pdf": c.pdf_of([page], 216),
                   "html": c._table_html(row["html"], [x for line in row["cells"] for x in line])}


def read(item):
    import tempfile
    import docstruct
    from docstruct.ocr import get_backend
    calls = []

    def backend(image, languages):
        words = get_backend("paddleocr")(image, languages)
        calls.append([asdict(w) for w in words])
        return words
    with tempfile.NamedTemporaryFile(suffix=".pdf") as f:
        f.write(item["pdf"]); f.flush()
        docstruct.parse(f.name, extraction_backend=backend)
    return {**item, "words": calls}


if __name__ == "__main__":
    which = sys.argv[1]
    with Pool(4) as pool:
        done = pool.map(read, list(items(which)), chunksize=2)
    pickle.dump(done, open(f"tables_{which}.pickle", "wb"))
    print(which, len(done))
