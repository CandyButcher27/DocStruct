import { execFileSync } from "node:child_process";
import { readFileSync, readdirSync, writeFileSync } from "node:fs";
import { command, parse } from "docstruct-rag";

const start = performance.now();
for (const name of readdirSync("pdfs").filter(name => name.endsWith(".pdf"))) {
  const pdf = "pdfs/" + name;
  const records = await parse(pdf, { format: "records" });
  writeFileSync(pdf.slice(0, -4) + ".json", JSON.stringify(records));
}
const packages = {
  "npm/docstruct-rag": JSON.parse(readFileSync("node_modules/docstruct-rag/package.json", "utf8")).version,
  node: process.version,
};
// Use the wrapper's own uvx constraints to inspect the Python packages that parsed the PDFs.
const [program, args] = command();
const prefix = process.env.DOCSTRUCT_PYTHON ? [] : [...args.slice(0, -1), "python"];
execFileSync(program, [...prefix, "-I", "published.py", process.argv[2], JSON.stringify(packages),
  String((performance.now() - start) / 1000)], { stdio: "inherit" });
