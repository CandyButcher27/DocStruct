import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

if sys.platform == "linux":
    import ctypes
    import errno
    import resource

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "https://digitalcorpora.s3.amazonaws.com/corpora/files/CC-MAIN-2021-31-PDF-UNTRUNCATED/zipfiles"
LIMIT = 300


def restrict():
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype = ctypes.c_void_p
    ctx = ctypes.c_void_p(lib.seccomp_init(0x7FFF0000))
    if not ctx:
        raise RuntimeError("seccomp init failed")
    for name in (b"socket", b"socketpair", b"io_uring_setup"):
        nr = lib.seccomp_syscall_resolve_name(name)
        if nr < 0 or lib.seccomp_rule_add(ctx, 0x50000 | errno.EPERM, nr, 0):
            raise RuntimeError("seccomp rule failed")
    if lib.seccomp_load(ctx):
        raise RuntimeError("seccomp load failed")


def words(text):
    return re.findall(r"\w+", text.casefold())


def reference(path, row):
    import pypdfium2 as pdf

    counts = Counter()
    row["opens"] = False
    try:
        with pdf.PdfDocument(path) as doc:
            row.update(opens=True, pages=len(doc))
            images = bool(len(doc))
            has_text = False
            for page in doc:
                text = page.get_textpage().get_text_bounded()
                counts.update(words(text))
                has_text |= bool(text.strip())
                types = {obj.type for obj in page.get_objects()}
                types.discard(pdf.raw.FPDF_PAGEOBJ_FORM)
                images &= types == {pdf.raw.FPDF_PAGEOBJ_IMAGE}
                page.close()
            row.update(has_text=has_text, images_only=images, pdfium_words=counts.total())
            return counts
    except MemoryError:
        raise
    except Exception:
        return Counter()


def failure(exc):
    frames = []
    arg = exc.args[0] if len(exc.args) == 1 and type(exc.args[0]) is str else ""
    safe = arg in {"division by zero", "list index out of range", "tuple index out of range",
                   "maximum recursion depth exceeded", "math range error"}
    for frame, line in traceback.walk_tb(exc.__traceback__):
        code = frame.f_code
        module = frame.f_globals.get("__name__", "")
        if module.startswith("docstruct."):
            frames.append(f"{module}.{code.co_name}:{line}")
        safe |= arg in code.co_consts
    return dict(error=type(exc).__name__, message=arg[:150] if safe else "[redacted]", frames=frames[-3:])


def worker(path, output, repeat):
    if sys.platform == "linux":
        restrict()
    import docstruct

    row = {}
    try:
        baseline = reference(path, row)
        output.write_text(json.dumps(row))
        start = time.monotonic()
        doc = docstruct.parse(path)
        doc.structure()
        _ = doc.markdown
        row["parse_seconds"] = time.monotonic() - start
        found = Counter(w for c in doc.chunks for w in words(c.content))
        share = (found & baseline).total() / baseline.total() if baseline else None
        row.update(outcome="ok" if doc.chunks else "empty", chunks=len(doc.chunks),
                   words=found.total(), word_share=share)
        if repeat:
            row["same_chunks"] = doc.chunks == docstruct.parse(path).chunks
    except Exception as exc:
        cause = exc
        while cause:
            if isinstance(cause, MemoryError):
                os._exit(42)
            cause = cause.__cause__ or cause.__context__
        row.update(outcome="typed" if isinstance(exc, docstruct.DocStructError) else "exception",
                   **failure(exc))
    output.write_text(json.dumps(row))


def measure(path, repeat=False):
    output = path.with_suffix(".json")
    cmd = [sys.executable, str(Path(__file__).resolve()), "_worker", str(path), str(output), str(int(repeat))]
    env = {k: os.environ[k] for k in ("SystemRoot", "PATH", "LD_LIBRARY_PATH") if k in os.environ}
    env.update(PYTHONPATH=str(ROOT), OPENBLAS_NUM_THREADS="1")
    start = time.monotonic()
    peak = None
    timeout = False
    with subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL) as proc:
        if sys.platform == "linux":
            while True:
                pid, status, usage = os.wait4(proc.pid, os.WNOHANG)
                if pid:
                    proc.returncode = os.waitstatus_to_exitcode(status)
                    peak = usage.ru_maxrss / 1024
                    break
                if time.monotonic() - start >= LIMIT:
                    timeout = True
                    os.kill(proc.pid, 9)
                time.sleep(0.01)
        else:
            try:
                proc.wait(LIMIT)
            except subprocess.TimeoutExpired:
                timeout = True
                proc.kill()
    seconds = time.monotonic() - start
    try:
        row = json.loads(output.read_text()) if output.exists() else {}
    except json.JSONDecodeError:
        row = {}
    if timeout:
        row.update(outcome="timeout")
    elif proc.returncode == 42:
        row.update(outcome="oom")
    elif proc.returncode < 0:
        row.update(outcome="signal", signal=-proc.returncode)
    elif proc.returncode or "outcome" not in row:
        row.update(outcome="exception", error=f"exit code {proc.returncode}")
    return dict(row, seconds=seconds, peak_mb=peak)


def run(shard, shards, count, out):
    if sys.platform != "linux" or os.getenv("GITHUB_ACTIONS") != "true":
        raise SystemExit("Dataset runs require GitHub Actions on Linux")
    number = random.Random(202131 + shard).randrange(shard * 7933 // shards, (shard + 1) * 7933 // shards)
    block = number // 1000 * 1000
    url = f"{SOURCE}/{block:04d}-{block + 999:04d}/{number:04d}.zip"
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "sample.zip"
        with urllib.request.urlopen(url, timeout=120) as src, archive.open("wb") as dest:
            shutil.copyfileobj(src, dest)
        with zipfile.ZipFile(archive) as z:
            files = sorted((hashlib.sha256(f.filename.encode()).hexdigest(), i)
                           for i, f in enumerate(z.infolist()) if f.filename.lower().endswith(".pdf"))
            for index, (digest, i) in enumerate(files[:count], 1):
                with tempfile.TemporaryDirectory(dir=tmp) as folder:
                    path = Path(folder) / "input.pdf"
                    with z.open(z.infolist()[i]) as src, path.open("wb") as dest:
                        shutil.copyfileobj(src, dest)
                    row = measure(path, index % 10 == 0)
                rows.append(dict(id=f"{number:04d}-{digest[:20]}", **row))
                stage = out.with_suffix(".tmp")
                stage.write_text(json.dumps(dict(shard=shard, rows=rows)))
                stage.replace(out)
            if len(rows) != count:
                raise RuntimeError("Too few PDFs in archive")


def rate(label, k, n):
    z = 1.96
    p = k / n
    center = k + z*z / 2
    radius = z * math.sqrt(k * (1 - p) + z*z / 4)
    low = max(0, (center - radius) / (n + z*z))
    high = min(1, (center + radius) / (n + z*z))
    return f"| {label} | {k}/{n} | {p:.2%} | {low:.2%} to {high:.2%} |"


def summary(directory, out, shards, count):
    data = {}
    for file in directory.glob("*.json"):
        result = json.loads(file.read_text())
        data[result["shard"]] = result["rows"]
    lines = [f"Lost shard {i} ({len(data.get(i, []))}/{count} files)\n"
             for i in range(shards) if len(data.get(i, [])) != count]
    rows = [row for i in range(shards) for row in data.get(i, [])]
    n = len(rows)
    lines += [f"# Robustness ({n}/{shards * count} files)", ""]
    if n:
        outcomes = Counter(r["outcome"] for r in rows)
        scans = sum(1 for r in rows if r["outcome"] == "empty" and r.get("images_only")
                    and r.get("has_text") is False)
        lines += ["| Outcome | Files | Share | Wilson 95% |", "|---|---:|---:|---:|"]
        for key in ("ok", "empty", "typed", "exception", "timeout", "oom", "signal"):
            lines.append(rate(key, outcomes[key], n))
        lines.append(rate("Image-only empty without text", scans, n))
        lines.append(rate("OK, scan or typed error", outcomes["ok"] + scans + outcomes["typed"], n))
        for key, label in [("opens", "PDFium opened"), ("same_chunks", "Identical repeat")]:
            values = [r[key] for r in rows if key in r]
            if values:
                lines.append(rate(label, sum(values), len(values)))
        lines += ["", "## Seconds", "", "| Measurement | Median | p95 |", "|---|---:|---:|"]
        for label, values in [
            ("File including worker and checks", [r["seconds"] for r in rows]),
            ("Page including worker and checks", [r["seconds"]/r["pages"] for r in rows if r.get("pages")]),
            ("First parse and rendering per file", [r["parse_seconds"] for r in rows if "parse_seconds" in r]),
            ("First parse and rendering per page", [r["parse_seconds"]/r["pages"] for r in rows
                                                     if "parse_seconds" in r and r.get("pages")]),
        ]:
            if values:
                p95 = sorted(values)[math.ceil(.95 * len(values)) - 1]
                lines.append(f"| {label} | {statistics.median(values):.4f} | {p95:.4f} |")
        lines += ["", "## Slowest ten", ""]
        for r in sorted(rows, key=lambda r: -r["seconds"])[:10]:
            lines.append(f"- {r['id']} ({r['seconds']:.3f} s)")
        lines += ["", "## Word share under 0.5", ""]
        for r in rows:
            if r.get("word_share") is not None and r["word_share"] < .5:
                lines.append(f"- {r['id']} ({r['word_share']:.4f})")
        lines += ["", "## Exceptions", ""]
        errors = Counter((r["error"], (r.get("frames") or ["outside docstruct"])[-1])
                         for r in rows if "error" in r)
        for (kind, frame), total in errors.most_common():
            lines.append(f"- {total} {kind} at {frame}")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    config = json.loads((ROOT / ".github/robust.json").read_text())
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("matrix")
    sample = commands.add_parser("run")
    sample.add_argument("--shard", type=int, required=True)
    for key in ("shards", "count"):
        sample.add_argument(f"--{key}", type=int, default=config[key])
    report = commands.add_parser("summary")
    report.add_argument("directory", type=Path)
    for cmd in (sample, report):
        cmd.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "matrix":
        print("matrix=" + json.dumps({"include": [dict(config, shard=i) for i in range(config["shards"])]}))
    elif args.command == "run":
        run(args.shard, args.shards, args.count, args.out)
    else:
        summary(args.directory, args.out, **config)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        try:
            worker(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]))
        except MemoryError:
            os._exit(42)
    else:
        main()
