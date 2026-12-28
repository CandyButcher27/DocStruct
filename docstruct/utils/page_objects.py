"""Build pdfplumber page objects with only the attributes DocStruct reads."""

from __future__ import annotations

from math import hypot, isfinite

from pdfminer.converter import PDFPageAggregator
from pdfminer.layout import LTChar, LTCurve, LTLine, LTRect
from pdfminer.pdffont import PDFType3Font
from pdfminer.pdfinterp import PDFPageInterpreter
from pdfminer.pdftypes import dict_value, resolve1, stream_value
from pdfminer.psparser import LIT
from pdfminer.utils import apply_matrix_pt, apply_matrix_rect, get_bound

from docstruct import config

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


def _outside(box, clip, padding=0):
    x0, y0, x1, y1 = box
    left, bottom, right, top = clip
    return (
        left > right or bottom > top
        or x1 + padding < left or y1 + padding < bottom
        or x0 - padding > right or y0 - padding > top
    )


class _Device(PDFPageAggregator):
    def begin_page(self, page, ctm):
        self.page_matrix = ctm
        super().begin_page(page, ctm)
        unit = resolve1(page.attrs.get("UserUnit", 1))
        self.tolerance = config.CLIP_TOLERANCE_PT / (
            unit if isinstance(unit, (float, int)) and unit > 0 else 1
        )
        self.figures = []
        self.stroke_width = 1
        self.clip = None
        self.page_box = self.cur_item.bbox
        if page.cropbox != page.mediabox:
            self.intersect(apply_matrix_rect(ctm, page.cropbox))

    def intersect(self, box):
        if not all(map(isfinite, box)):
            return
        x0, y0, x1, y1 = box
        t = self.tolerance
        if self.clip is None:
            left, bottom, right, top = self.page_box
            if x0 <= left and y0 <= bottom and x1 >= right and y1 >= top:
                return
            self.clip = x0 - t, y0 - t, x1 + t, y1 + t
        else:
            left, bottom, right, top = self.clip
            self.clip = (
                max(left, x0 - t), max(bottom, y0 - t),
                min(right, x1 + t), min(top, y1 + t),
            )

    def begin_figure(self, name, bbox, matrix):
        self.figures.append((self.ctm, self.clip, self.stroke_width))
        super().begin_figure(name, bbox, matrix)
        self.intersect(apply_matrix_rect(self.cur_item.matrix, bbox))

    def end_figure(self, name):
        super().end_figure(name)
        self.ctm, self.clip, self.stroke_width = self.figures.pop()

    def render_image(self, name, stream):
        if self.clip is None or not _outside(self.cur_item.bbox, self.clip):
            super().render_image(name, stream)

    def paint_path(self, gstate, stroke, fill, evenodd, path):
        objects = self.cur_item._objs
        start = len(objects)
        super().paint_path(gstate, stroke, fill, evenodd, path)
        if self.clip is None or len(objects) != start + 1:
            return
        obj = objects[-1]
        box = obj.bbox
        if type(obj) is LTCurve and obj.original_path:
            box = get_bound(pt for segment in obj.original_path for pt in segment[1:])
        padding = 0
        if stroke:
            a, b, c, d, _, _ = self.ctm
            padding = self.stroke_width * max(hypot(a, c), hypot(b, d)) / 2
        if _outside(box, self.clip, padding):
            objects.pop()

    def render_char(self, matrix, font, fontsize, scaling, rise, *args, **kwargs) -> float:
        advance = super().render_char(matrix, font, fontsize, scaling, rise, *args, **kwargs)
        char = self.cur_item._objs[-1]
        if isinstance(font, PDFType3Font) and not char.upright:
            _turn_type3_upright(char, font, fontsize, rise)
        if self.clip is not None and _outside(char.bbox, self.clip):
            self.cur_item._objs.pop()
        return advance


class _Interpreter(PDFPageInterpreter):
    def init_state(self, ctm):
        super().init_state(ctm)
        self.saved = []
        self.last_path = None

    def do_q(self):
        super().do_q()
        self.saved.append((self.device.clip, self.device.stroke_width))

    def do_Q(self):
        if self.saved:
            self.device.clip, self.device.stroke_width = self.saved.pop()
        super().do_Q()

    def do_w(self, width):
        super().do_w(width)
        if isinstance(width, (float, int)):
            self.device.stroke_width = abs(width)

    def do_W(self):
        if not self.curpath or self.curpath[0][0] != "m":
            return
        key = self.ctm, self.curpath, self.device.clip
        if key == self.last_path:
            self.device.clip = self.last_clip
            return
        points = [
            apply_matrix_pt(self.ctm, (x, y))
            for segment in self.curpath
            for x, y in zip(segment[1::2], segment[2::2])
        ]
        if all(isfinite(x) and isfinite(y) for x, y in points):
            self.device.intersect(get_bound(points))
        self.last_path = key
        self.last_clip = self.device.clip

    do_W_a = do_W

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
