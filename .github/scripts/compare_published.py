import json
import os
import sys
from pathlib import Path

from pdfs import PDFS

SYSTEMS = ("ubuntu-latest", "windows-latest", "macos-latest")
RUNS = [
    *(f"pip-{os_name}-{version}" for os_name in SYSTEMS for version in ("3.13", "3.11")),
    *(f"npm-{os_name}" for os_name in SYSTEMS),
    "offline",
]


def compare(reports, names, pdfs):
    lines = [
        f"Compared with {names[0]} in order of text / text with section and pages / regions.",
        "",
        "| PDF | " + " | ".join(names) + " |",
        "|---|" + "---|" * len(names),
    ]
    failed = False
    for pdf in pdfs:
        row = [pdf]
        reference = reports.get(names[0], {}).get("pdfs", {}).get(pdf)
        for name in names:
            result = reports.get(name, {}).get("pdfs", {}).get(pdf)
            if not reference or not result:
                row.append("missing" if not result else "no baseline")
                failed = True
                continue
            status = ["same" if result[k] == reference[k] else "differs" for k in ("text", "structure", "regions")]
            failed |= "differs" in status[:2]
            if status[2] == "differs":
                print(f"::warning::{name} {pdf} source regions differ")
            row.append(" / ".join(status))
        lines.append("| " + " | ".join(row) + " |")

    versions = {name: report["packages"] for name, report in reports.items()}
    for package in sorted({key for packages in versions.values() for key in packages}):
        values = {name: packages.get(package, "-") for name, packages in versions.items()}
        if len(set(values.values())) > 1:
            print(package, " ".join(f"{name}={value}" for name, value in values.items()))
    return "\n".join(lines), failed


if __name__ == "__main__":
    names = sys.argv[1:] or RUNS
    reports = {}
    for name in names:
        path = Path("results", name + ".json")
        if path.exists():
            reports[name] = json.loads(path.read_text(encoding="utf-8"))
    table, failed = compare(reports, names, PDFS)
    print(table)
    if not sys.argv[1:]:
        Path(os.environ["GITHUB_STEP_SUMMARY"]).write_text(table + "\n", encoding="utf-8")
    sys.exit(failed)
