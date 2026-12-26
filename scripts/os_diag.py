import hashlib, json, sys
from pathlib import Path
import docstruct
from docstruct import layout
h = lambda b: hashlib.sha256(b).hexdigest()[:10]
real = layout._heron_batch
out = {}
for name in ("academic__2405.14458v1", "academic__2409.01704v1", "finance__AMAZON_2017_10K"):
    path = next(Path("data/ohrbench").rglob(name + ".pdf"))
    pages = []
    def spy(images):
        images = list(images)
        res = real(images)
        for im, r in zip(images, res):
            pages.append([h(im.tobytes()), im.size, r])
        return res
    layout._heron_batch = spy
    d = docstruct.parse(path, layout="heron")
    g = docstruct.parse(path)
    out[name] = {"pages": pages, "rules": h(json.dumps([[b.text, b.bbox.x0, b.bbox.y0, b.bbox.x1, b.bbox.y1] for b in g.blocks]).encode()),
                 "blocks": [[b.page_num, b.label, b.text, b.bbox.x0, b.bbox.y0, b.bbox.x1, b.bbox.y1] for b in d.blocks]}
Path("diag.json").write_text(json.dumps(out), encoding="utf-8")
