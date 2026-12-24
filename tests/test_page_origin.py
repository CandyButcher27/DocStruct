import pytest

import docstruct
from docstruct.errors import open_pdf
from tests.raw_pdf import text, write_pdf


def _body(dx, dy):
    return b"".join(text(72 + dx, 700 + dy - 14 * i, f"line {i} of body text here") for i in range(4))


def _parse(path, box, dx=0, dy=0, extra=b""):
    return docstruct.parse(write_pdf(path, [(b"/MediaBox[%s]%s" % (box, extra), _body(dx, dy))]))


@pytest.mark.parametrize("extra", [b"", b"/Rotate 180"])
@pytest.mark.parametrize("box, dx, dy", [
    (b"1000 1000 1612 1792", 1000, 1000),
    (b"100 0 712 792", 100, 0),
    (b"0 100 612 892", 0, 100),
    (b"-100 -100 512 692", -100, -100),
    (b"612 792 0 0", 0, 0),
    (b"0 792 612 0", 0, 0),
    (b"712 892 100 100", 100, 100),
])
def test_blocks_do_not_depend_on_the_mediabox_origin(tmp_path, box, dx, dy, extra):
    expected = _parse(tmp_path / "zero.pdf", b"0 0 612 792", extra=extra)
    moved = _parse(tmp_path / "moved.pdf", box, dx, dy, extra=extra)
    assert moved.text == expected.text
    for got, want in zip(moved.blocks, expected.blocks, strict=True):
        assert vars(got.bbox) == pytest.approx(vars(want.bbox))


def test_rotated_page_with_an_offset_origin_starts_at_zero(tmp_path):
    pdf = write_pdf(tmp_path / "r.pdf", [(b"/MediaBox[100 200 712 992]/Rotate 90", _body(100, 200))])
    with open_pdf(str(pdf)) as doc:
        page = doc.pages[0]
        assert page.bbox == (0, 0, 792, 612)
        assert all(0 <= c["x0"] <= 792 and 0 <= c["top"] <= 612 for c in page.chars)
