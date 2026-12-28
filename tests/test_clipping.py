from docstruct.errors import load_page, open_pdf
from docstruct.geometry.detector import detect_page
from docstruct.utils.page_objects import use_slim_objects
from tests.raw_pdf import text, write_objects, write_pdf


def _stream(attrs, content):
    return b"<<%s/Length %d>>stream\n%s\nendstream" % (attrs, len(content), content)


def test_nested_form_boxes_and_hidden_image(tmp_path):
    content = (
        b"q 120 120 150 150 re W n /Outer Do Q\n"
        + text(120, 80, "caption")
        + b"q 0 0 50 50 re W n 200 0 0 200 300 300 cm /Photo Do Q"
    )
    outer = b"q 30 30 100 100 re W* n /Inner Do Q\n" + text(40, 15, "outer")
    inner = (
        text(40, 40, "kept") + text(40, 15, "below")
        + text(40, 110, "above") + text(100, 40, "right")
    )
    path = write_objects(tmp_path / "forms.pdf", [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 600 600]/Contents 4 0 R"
        b"/Resources<</Font<</F1 5 0 R>>/XObject<</Outer 6 0 R/Photo 8 0 R>>>>>>",
        _stream(b"", content),
        b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
        _stream(b"/Type/XObject/Subtype/Form/BBox[10 10 130 90]/Matrix[2 0 0 2 100 100]"
                b"/Resources<</Font<</F1 5 0 R>>/XObject<</Inner 7 0 R>>>>", outer),
        _stream(b"/Type/XObject/Subtype/Form/BBox[0 0 150 150]"
                b"/Resources<</Font<</F1 5 0 R>>>>", inner),
        _stream(b"/Type/XObject/Subtype/Image/Width 1/Height 1"
                b"/ColorSpace/DeviceGray/BitsPerComponent 8", b"\x00"),
    ])
    with open_pdf(path) as pdf:
        page = pdf.pages[0]
        use_slim_objects(page)
        load_page(page)
        assert "".join(c["text"] for c in page.chars) == "keptoutercaption"
        assert not page.images
        assert all(p.label != "figure" for p in detect_page(page, 0))


def test_rotated_page_crop_clip_restore_and_tolerance(tmp_path):
    attrs = b"/MediaBox[100 200 700 1000]/CropBox[150 250 650 950]/Rotate 90"
    content = (
        b"100 200 600 800 re W n\n"
        + text(200, 220, "cropped") + text(200, 300, "before")
        + b"q 200 400 100 100 re W* n\n"
        + text(220, 395, "partial") + text(301, 450, "A") + text(302, 450, "B")
        + b"q 250 350 100 100 re W n\n"
        + text(260, 370, "low") + text(210, 420, "left") + text(260, 420, "in")
        + b"Q 210 470 m 320 470 l S 310 400 m 400 400 l S\n"
        + b"310 400 50 50 re f 400 400 m 401 410 405 410 410 400 c S Q\n"
        + b"BT 3 Tr /F1 11 Tf 400 600 Td (scan) Tj ET"
    )
    path = write_pdf(tmp_path / "paths.pdf", [(attrs, content)])
    with open_pdf(path) as pdf:
        page = pdf.pages[0]
        load_page(page)
        assert "".join(c["text"] for c in page.chars) == "beforepartialAinscan"
        assert len(page.lines) == 1
        assert not page.rects and not page.curves
