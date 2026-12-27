import hashlib
import json
import platform
import sys
import time
from importlib.metadata import distributions
from pathlib import Path


def digest(values):
    data = json.dumps(values, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(data.encode()).hexdigest()


def hashes(records):
    regions = []
    for record in records:
        group = []
        for region in record["source_regions"]:
            box = region["bbox"]
            group.append([region["page"], None if box is None else [float(x) or 0.0 for x in box], region["type"]])
        regions.append(group)
    return {
        "chunks": len(records),
        "text": digest([r["text"] for r in records]),
        "structure": digest([[r["text"], r["section"], r["page_start"], r["page_end"]] for r in records]),
        "regions": digest(regions),
    }


if __name__ == "__main__":
    start = time.perf_counter()
    output = Path(sys.argv[1])
    packages = {d.name.lower().replace("_", "-"): d.version for d in distributions()}
    packages["python"] = platform.python_version()
    npm = len(sys.argv) > 2
    if npm:
        packages.update(json.loads(sys.argv[2]))
    else:
        import docstruct

    results = {}
    for pdf in sorted(Path("pdfs").glob("*.pdf")):
        if npm:
            records = json.loads(pdf.with_suffix(".json").read_text(encoding="utf-8"))
        else:
            records = docstruct.parse(pdf).records()
        results[pdf.name] = hashes(records)
        print(pdf.name, results[pdf.name], flush=True)
    seconds = time.perf_counter() - start + (float(sys.argv[3]) if npm else 0)
    report = {"packages": packages, "seconds": seconds, "pdfs": results}
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
