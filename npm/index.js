import { spawn } from "node:child_process";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const VERSION = "0.9.0";
// Fixes the Python dependencies too: the same PDF must give the same chunks next year.
// Must be later than the PyPI upload of VERSION, or uv does not find it.
const NEWEST = "2026-12-27T09:00:00Z";
const FORMATS = ["json", "records", "structure", "md", "text"];

/** Program and first arguments that run the docstruct command line. */
export function command({ python = process.env.DOCSTRUCT_PYTHON, ocr } = {}) {
  if (python) return [python, ["-m", "docstruct.cli"]];
  const name = ocr === "paddleocr" ? "docstruct-rag[ocr]" : "docstruct-rag";
  return ["uvx", ["--python", ">=3.11", "--exclude-newer", NEWEST, "--from", `${name}==${VERSION}`, "docstruct"]];
}

function run(program, args, signal) {
  return new Promise((done, fail) => {
    const child = spawn(program, args, {
      signal, windowsHide: true, stdio: ["ignore", "ignore", "pipe"],
      env: { ...process.env, PYTHONUTF8: "1" },
    });
    let stderr = "";
    child.stderr.setEncoding("utf8").on("data", (text) => { stderr = (stderr + text).slice(-8000); });
    child.on("error", (error) => fail(error.code !== "ENOENT" ? error : new Error(
      `docstruct-rag could not start "${program}". Install uv (https://docs.astral.sh/uv/), or set DOCSTRUCT_PYTHON ` +
      "to a Python that has the docstruct-rag package.", { cause: error })));
    child.on("close", (code) => (code === 0 ? done() : fail(new Error(stderr.trim() || `docstruct ended with code ${code}`))));
  });
}

export async function parse(pdf, { format = "json", ocr, languages, python, signal } = {}) {
  if (!FORMATS.includes(format)) throw new TypeError(`format must be one of ${FORMATS.join(", ")}`);
  const folder = await mkdtemp(join(tmpdir(), "docstruct-"));
  try {
    let path;
    if (pdf instanceof Uint8Array) await writeFile((path = join(folder, "input.pdf")), pdf);
    else path = resolve(pdf instanceof URL ? fileURLToPath(pdf) : pdf);
    const out = join(folder, "out");
    const [program, first] = command({ python, ocr });
    const args = [...first, "run", path, "--limit", "0", "--format", format, "--out", out];
    if (ocr) args.push("--extraction-backend", ocr);
    if (languages) args.push("--languages", [languages].flat().join(","));
    await run(program, args, signal);
    const text = await readFile(out, "utf8");
    return format === "md" || format === "text" ? text : JSON.parse(text);
  } finally {
    await rm(folder, { recursive: true, force: true, maxRetries: 3 });
  }
}
