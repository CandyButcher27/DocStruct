"""Hand-written PDFs, for page dictionaries no PDF library will produce."""


def text(x, y, words, size=11):
    return b"BT /F1 %d Tf %d %d Td (%s) Tj ET\n" % (size, x, y, words.encode())


def write_pdf(path, pages, font=b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>", extra=()):
    """``pages`` is a list of (raw page attributes, content stream)."""
    objs = [b"<</Type/Catalog/Pages 2 0 R>>", b"", font]
    kids = []
    for attrs, content in pages:
        objs.append(b"<</Length %d>>stream\n%s\nendstream" % (len(content), content))
        objs.append(b"<</Type/Page/Parent 2 0 R/Resources<</Font<</F1 3 0 R>>>>"
                    b"/Contents %d 0 R %s>>" % (len(objs), attrs))
        kids.append(b"%d 0 R" % len(objs))
    objs[1] = b"<</Type/Pages/Kids[%s]/Count %d>>" % (b" ".join(kids), len(kids))
    return write_objects(path, [*objs, *extra])


def write_objects(path, objs):
    out, offsets = b"%PDF-1.4\n", []
    for i, obj in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (i, obj)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer<</Size %d/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF" % (len(objs) + 1, xref)
    path.write_bytes(out)
    return path
