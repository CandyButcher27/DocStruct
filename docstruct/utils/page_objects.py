"""Build pdfplumber page objects with only the attributes DocStruct reads."""

from __future__ import annotations

from pdfminer.layout import LTChar, LTCurve, LTLine, LTRect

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
