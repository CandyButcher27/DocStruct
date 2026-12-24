"""Build pdfplumber page objects with only the attributes DocStruct reads."""

from __future__ import annotations

from pdfminer.layout import LTChar, LTCurve, LTLine, LTRect
from pdfminer.pdfinterp import PDFPageInterpreter
from pdfminer.pdftypes import dict_value, resolve1, stream_value
from pdfminer.psparser import LIT
from pdfplumber.page import PDFPageAggregatorWithMarkedContent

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


def parse_layout(page) -> None:
    """Do what ``page.layout`` does on first use, with DocStruct's interpreter."""
    device = PDFPageAggregatorWithMarkedContent(
        page.pdf.rsrcmgr, pageno=page.page_number, laparams=page.pdf.laparams
    )
    _Interpreter(page.pdf.rsrcmgr, device).process_page(page.page_obj)
    page._layout = device.get_result()
