"""One generated page through one tool: digital and scanned. Fails unless the scanned words come back."""
import subprocess, sys, pathlib
import pymupdf
tool = sys.argv[1]
d = pymupdf.open(); p = d.new_page()
p.insert_text((72, 80), "Quarterly Report", fontsize=22)
p.insert_text((72, 120), "Revenue increased during the second quarter.", fontsize=12)
for r in range(4):
    p.draw_line((72, 160 + r * 24), (372, 160 + r * 24))
for c in range(4):
    p.draw_line((72 + c * 100, 160), (72 + c * 100, 232))
for r, row in enumerate((("Region", "Units", "Price"), ("North", "120", "45"), ("South", "340", "52"))):
    for c, t in enumerate(row): p.insert_text((80 + c * 100, 177 + r * 24), t, fontsize=11)
d.save("digital.pdf")
s = pymupdf.open(); q = s.new_page(); q.insert_image(q.rect, pixmap=p.get_pixmap(dpi=200)); s.save("scan.pdf")
def sh(*a): subprocess.run(a, check=True)
def read(folder): return "\n".join(f.read_text("utf-8", "ignore") for f in pathlib.Path(folder).rglob("*.md"))
def run():
    if tool == "camelot":
        import camelot; return camelot.read_pdf("digital.pdf", flavor="lattice")[0].df.to_string()
    if tool == "tabula":
        import tabula; return tabula.read_pdf("digital.pdf", lattice=True, pages=1)[0].to_string()
    if tool == "ocrmypdf":
        sh("ocrmypdf", "scan.pdf", "o.pdf"); return pymupdf.open("o.pdf")[0].get_text()
    if tool == "docling":
        from docling.document_converter import DocumentConverter
        return DocumentConverter().convert("scan.pdf").document.export_to_markdown()
    if tool == "marker":
        sh("marker_single", "scan.pdf", "--output_dir", "mk"); return read("mk")
    if tool == "mineru":
        sh("mineru", "-p", "scan.pdf", "-o", "mu", "-b", "pipeline"); return read("mu")
    if tool == "surya":
        sh("surya_ocr", "scan.pdf", "--output_dir", "su"); return "\n".join(f.read_text("utf-8") for f in pathlib.Path("su").rglob("*.json"))
    if tool == "llamaindex":
        from llama_index.core import Document
        from llama_index.core.node_parser import SentenceSplitter
        return SentenceSplitter().get_nodes_from_documents([Document(text=pymupdf.open("digital.pdf")[0].get_text())])[0].text
    sys.path.insert(0, "scripts")
    import compare_tools
    return str(compare_tools.SYSTEMS[tool]("scan.pdf", ["en"]))
text = run()
found = [w for w in ("North", "340", "Region") if w in text]
print(tool, "found", found); print(text[:600])
sys.exit(len(found) < 3)
