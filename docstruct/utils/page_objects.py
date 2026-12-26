"""Build pdfplumber page objects with only the attributes DocStruct reads."""

from __future__ import annotations

from pdfminer.converter import PDFPageAggregator
from pdfminer.layout import LTChar, LTCurve, LTLine, LTRect
from pdfminer.pdffont import PDFType3Font
from pdfminer.pdfinterp import PDFPageInterpreter
from pdfminer.pdftypes import dict_value, resolve1, stream_value
from pdfminer.psparser import LIT

_GRAPHICS = {LTLine: "line", LTRect: "rect", LTCurve: "curve"}


def use_slim_objects(page) -> None:
    """Make ``page`` build slim characters and graphics when it is first parsed.

    ``Page.process_object`` recursively resolves every attribute of every glyph and
    path (colours, matrices, colour spaces, path operators), about 40% of the time to
    parse a text page, and nothing here or in pdfplumber's text and table code reads
    them. Values that are kept are computed exactly as pdfplumber computes them.
    """
    full = page.process_object
    height, doctop = page.height, page.initial_doctop
    mb_x0, mb_top = page.mediabox[:2]

    def process_object(obj):
        kind = "char" if type(obj) is LTChar else _GRAPHICS.get(type(obj))
        if kind is None or (kind == "char" and not isinstance(obj.fontname, str)):
            return full(obj)
        top = (height - obj.y1) + mb_top
        slim = {
            "object_type": kind,
            "x0": obj.x0 + mb_x0,
            "x1": obj.x1 + mb_x0,
            "y0": obj.y0,
            "y1": obj.y1,
            "top": top,
            "bottom": (height - obj.y0) + mb_top,
            "doctop": doctop + top,
            "width": obj.width,
            "height": obj.height,
        }
        if kind == "char":
            slim["text"] = obj.get_text()
            slim["fontname"] = obj.fontname
            slim["size"] = obj.size
            slim["upright"] = obj.upright
        elif kind == "curve":
            slim["pts"] = [page.point2coord(pt) for pt in obj.pts]
        return slim

    page.process_object = process_object


# A glyph box taller than this many ems means the em is not the type size. Type 3 fonts
# seen either stay under 2.5 or (bitmap fonts with an identity matrix) start at 40.
_TYPE3_MAX_EMS = 5


def _turn_type3_upright(char: LTChar, font: PDFType3Font, fontsize: float, rise: float) -> None:
    """Correct a Type 3 character that its font's own matrix flips back upright.

    pdfminer looks at the text matrix only, so it calls the character mirrored. Its em
    is no guide either when the text matrix does all the scaling; the glyph box is.
    """
    a, b, c, d, _, baseline = char.matrix
    em = d * fontsize
    fa, fb, fc, fd = font.matrix[:4]
    if b or c or fb or fc or a * fontsize * fa <= 0 or em * fd <= 0:
        return
    low, high = sorted(y * fd * em for y in (font.descent, font.ascent))
    if high - low <= _TYPE3_MAX_EMS * abs(em):
        high = low + abs(em)
    baseline += d * rise
    char.set_bbox((char.x0, baseline + low, char.x1, baseline + high))
    char.size = char.height
    char.upright = True


class _Device(PDFPageAggregator):
    def begin_page(self, page, ctm):
        self.page_matrix = ctm
        super().begin_page(page, ctm)

    def render_char(self, matrix, font, fontsize, scaling, rise, *args, **kwargs) -> float:
        advance = super().render_char(matrix, font, fontsize, scaling, rise, *args, **kwargs)
        char = self.cur_item._objs[-1]
        if isinstance(font, PDFType3Font) and not char.upright:
            _turn_type3_upright(char, font, fontsize, rise)
        return advance


class _Interpreter(PDFPageInterpreter):
    def init_resources(self, resources) -> None:
        """Read a colour profile without its component count (/N) as plain RGB.

        pdfminer rejects the whole document over it. Colour is never used here.
        """
        spaces = dict_value(dict_value(resources or {}).get("ColorSpace", {}))
        for name, spec in spaces.items():
            spec = resolve1(spec)
            if isinstance(spec, list) and len(spec) > 1 and resolve1(spec[0]) is LIT("ICCBased"):
                if "N" not in stream_value(spec[1]):
                    spaces[name] = LIT("DeviceRGB")
        super().init_resources(resources)


def parse_layout(page):
    """Fill what ``page.layout`` returns, as pdfplumber does but without its tag ids."""
    device = _Device(page.pdf.rsrcmgr, pageno=page.page_number, laparams=page.pdf.laparams)
    _Interpreter(page.pdf.rsrcmgr, device).process_page(page.page_obj)
    page._layout = device.get_result()
    return device.page_matrix
