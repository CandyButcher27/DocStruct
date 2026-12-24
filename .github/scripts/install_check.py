import subprocess
import sys
from pathlib import Path

import docstruct

extra = sys.argv[1] if len(sys.argv) > 1 else ""
assert "site-packages" in docstruct.__file__, docstruct.__file__

# A minimal two-paragraph PDF, written by hand so the core check needs no extra.
lines = ["1 Introduction"] + [f"Sentence number {i} describes the quarterly revenue." for i in range(30)]
stream = "BT /F1 11 Tf 72 740 Td 14 TL " + " ".join(f"({t}) Tj T*" for t in lines) + " ET"
objects = [
    "<< /Type /Catalog /Pages 2 0 R >>",
    "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
    "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R"
    " /Resources << /Font << /F1 5 0 R >> >> >>",
    f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream",
    "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
]
out, offsets = "%PDF-1.4\n", []
for n, body in enumerate(objects, 1):
    offsets.append(len(out))
    out += f"{n} 0 obj\n{body}\nendobj\n"
xref = len(out)
out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
out += "".join(f"{o:010d} 00000 n \n" for o in offsets)
out += f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
pdf = Path("check.pdf")
pdf.write_bytes(out.encode("latin-1"))

doc = docstruct.parse(pdf)
assert "Sentence number 29" in doc.text and len(doc.chunks) >= 1
assert docstruct.parse_bytes(pdf.read_bytes()).text == doc.text
assert docstruct.rag(pdf).ask("What about sentence number 29?", llm=lambda p: p).count("Sentence number 29") == 1


def cli(*args):
    subprocess.run([sys.executable, "-m", "docstruct.cli", *args], check=True)


cli("run", str(pdf), "--format", "md", "--out", "check.md")
if extra in ("viz", "all"):
    cli("visualize", str(pdf), "--out", "annotated.pdf")
    assert Path("annotated.pdf").stat().st_size
if extra in ("langchain", "all"):
    assert doc.to_langchain()[0].page_content
if extra in ("llamaindex", "all"):
    assert doc.to_llamaindex()[0].text
if extra in ("retrieval", "all"):
    cli("index", str(pdf), "--db", "db")
    cli("query", "quarterly revenue", "--db", "db")
    cli("query", "quarterly revenue", "--db", "db", "--hybrid")
if extra in ("benchmark", "all"):
    from docstruct.eval.adapters.langchain_adapter import LangChainAdapter
    from docstruct.eval.adapters.pymupdf4llm_adapter import PyMuPDF4LLMAdapter  # noqa: F401

    assert LangChainAdapter().chunk(str(pdf))
print("ok", docstruct.__version__, sys.version.split()[0], extra or "core")
