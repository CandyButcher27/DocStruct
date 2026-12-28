"""Central configuration: every numeric threshold the pipeline uses.

No magic numbers live in pipeline code. Values marked ``# unvalidated``
are inherited from the v0 prototype and have not yet been tuned against the
annotated evaluation set.

Per-parse overrides go through :func:`override` (used by ``parse(config=...)``). They
live in a context variable, not in the module globals: an overridden parse in one thread
or asyncio task is invisible to every other one, and overrides nest, inner values
winning. Pipeline code still just reads ``config.NAME``; the class swap at the bottom
of this file makes that lookup check the context first. Assigning ``config.NAME = x``
changes the process-wide default, which ``parse_many`` workers do not see.
"""

from __future__ import annotations

import contextlib
import contextvars
import sys
import types

_overrides: contextvars.ContextVar[dict] = contextvars.ContextVar("docstruct_config", default={})


def active_overrides() -> dict:
    """The overrides in effect in this context, to hand to another process."""
    return dict(_overrides.get())


@contextlib.contextmanager
def override(**values):
    """Override config values in the calling context for the duration of the block."""
    unknown = [k for k in values if k not in _NAMES]
    if unknown:
        raise AttributeError(f"unknown config keys: {unknown}")
    token = _overrides.set({**_overrides.get(), **values})
    try:
        yield
    finally:
        _overrides.reset(token)


# --- Block deduplication ---
# Of two proposals on a page overlapping above this IoU, the more confident one stays.
NMS_IOU_THRESHOLD = 0.5  # unvalidated
BLOCK_CONFIDENCE_SCALE = 0.60  # unvalidated; Block final confidence = detector score x this

CLIP_TOLERANCE_PT = 1.0  # Distance beyond a PDF clip edge retained for the MDPI caption check

# --- Label-aware containment ---
# Suppress a text block only when >= CONTAINMENT_MIN_RATIO of its area is inside a
# table block whose serialized text already covers its words. The one case where
# content provably exists twice; naive containment suppression lost 28% of content
# (decisions.md), so every other nested case is left alone. Targets the benchmark's
# 2.06x duplication. [MEASURE with duplication as primary readout, MRR as guard]
LABEL_AWARE_CONTAINMENT = False
CONTAINMENT_MIN_RATIO = 0.9

# --- Reading order ---
# 100 against 40 on 3,558 OHR-Bench and 745 UDA questions: region Recall@5 +0.002 on the first,
# page -0.004 on the second, not significant (run 51694433974). Kept at 40.
CAPTION_MAX_DISTANCE = 40.0  # points of space between a caption and what it names

# --- Text extraction ---
# pdfplumber inserts a space when the gap between two characters exceeds a
# tolerance. Its default is a flat 3pt, which is wider than the real inter-word gap
# in small type, so author lines, footnotes and table cells come out with the words
# run together ("IreneAmerini1,ElenaBalashova2"). Scaling the tolerance by font size
# instead fixes small text without over-splitting large headings.
TEXT_X_TOLERANCE_RATIO = 0.15

# 1,000 random web PDFs: 5 had CID placeholders. Minimum box IoU for a PDFium match.
CID_MIN_IOU = 0.4
# A subscript or superscript is this small next to the character it follows, and this
# close to it (ems). The lower bound keeps the text beside a drop cap out. On the tuning
# half of the olmOCR order tests the rule takes 0.853 to 0.875; 0.5, 0.75-0.95 and
# 0.1-0.5 in place of the three values below give 0.869, 0.875 and 0.872-0.875.
SCRIPT_MIN_SIZE = 0.4
SCRIPT_MAX_SIZE = 0.85
SCRIPT_MAX_GAP = 0.25
# Collapse the duplicated offset glyphs that faux-bold rendering produces
# ("Trannsfer hhave mmeanings") with pdfplumber's page.dedupe_chars before
# extraction. Fixes the doubled-glyph bug on doc1. [MEASURE on doc1 + full ablation]
DEDUPE_CHARS = False
# Apply Unicode NFKC normalization and strip soft hyphens (U+00AD) so ligatures
# ("fi"/"fl") and invisible hyphens stop breaking exact substring matching in
# retrieval and in the benchmark's containment scoring. Gold is generated from raw
# text, so normalize both sides or neither. [MEASURE]
NORMALIZE_TEXT = False
# Rejoin words split by a hard line-break hyphen ("trans-\nfer" -> "transfer"), the
# same class of failure the x-tolerance fix addressed for spacing. [MEASURE]
DEHYPHENATE = False

# --- OCR (ocr.py) ---
# Name of a backend in ocr.BACKENDS, or a function; None reads digital text only.
EXTRACTION_BACKEND = None
# "heron", or a function (image, page index) -> [(label, score, x0, y0, x1, y1), ...] with 0..1 coordinates.
LAYOUT_BACKEND = None
LAYOUT_BATCH_SIZE = 2  # CPU seconds/page, paired vs single at 160 dpi
LAYOUT_DPI = 160  # 53/53 digital boxes at IoU >= 0.9 vs 200 dpi, extra detection on scans
LAYOUT_MIN_SCORE = 0.5  # Heron headings and no_leak
LAYOUT_DUPLICATE = 0.8  # mutual box coverage in the headings experiment
LAYOUT_AMOUNT_SHARE = 0.06  # total_after_label on pages with repeated amounts
LAYOUT_MIN_AMOUNTS = 2  # total_after_label, ignore isolated numbers
LAYOUT_PHOTO_SHARE = 0.8  # item_in_chunk when a photograph covers the page
OCR_LANGUAGES = ("en",)
OCR_DPI = 200  # unvalidated
OCR_MAX_SIDE = 5000  # pixels; a larger page is drawn at a lower resolution
OCR_MIN_CONFIDENCE = 0.5  # unvalidated
OCR_MIN_CONFIDENCE_INDIC = 0.0  # 150 tuning images, characters right: 0.684 at 0.0, 0.618 at 0.5, plain Tesseract 0.688
OCR_MIN_CHARS = 20  # unvalidated; fewer native characters than this is a scanned page
OCR_GARBLED_SHARE = 0.3  # unvalidated; unmapped glyphs above this share: read the page image
OCR_CHECKBOX_SIZE = (5.0, 16.0)  # unvalidated; points, smallest and largest side
OCR_CHECKBOX_SIDES = 0.9  # unvalidated; share of each side that is inked
OCR_CHECKBOX_MARK = 0.08  # unvalidated; ink inside a ticked box
OCR_CHECKBOX_FULL = 0.8  # unvalidated; more ink is a bullet or a block, not a box
OCR_HEADER_RATIO = 1.2  # unvalidated; HEADER_SIZE_RATIO for text that was read by OCR
OCR_TIGHT_PITCH = 1.15  # unvalidated; line distances, for a line that goes on with the one above
OCR_SURE_HEADER = 1.5  # unvalidated; times the body size, a heading wherever it stands
# Headings of several lines on scans. Word F1 on 40 magazine and newspaper pages 0.489 to 0.676, on 20
# slides 0.773 to 0.807; the numbers below are for the former.
OCR_TITLE_GAP = 0.5  # line heights of space above and below; 0.663 at 0.4, 0.647 at 0.7
OCR_TITLE_REACH = 3.0  # line heights to the text below, unless in large type; at 5.0 slides fall to 0.774
OCR_TITLE_LINES = 5  # unvalidated
OCR_TITLE_WORDS = 25  # unvalidated
OCR_TITLE_RATIO = 1.09  # times the body size; 0.679 at 1.05, 0.628 at 1.15
OCR_TITLE_STYLED = 0.95  # the same in capitals or bold; 0.670 at 0.9, 0.660 at 1.0
OCR_STRAY_SIGNS = 0.05  # unvalidated; vowel signs with no letter before them
OCR_MIN_IMAGE_AREA = 0.03  # unvalidated; share of the page an image needs to be read
OCR_BLANK_ROW = 0.05  # ink of a blank pixel row, as a share of the fullest row; only 0.05 tried,
# table F1 on 4 simulated scans 0.842 -> 0.912 with Tesseract
OCR_MAX_SKEW = 7.0  # degrees; unvalidated
OCR_MIN_RULE = 30.0  # points; unvalidated
OCR_MAX_RULE_WIDTH = 4.0  # points; unvalidated
OCR_MIN_PICTURE_INK = 0.03  # unvalidated
OCR_SOLID_LINE = 0.9  # share of a line's height that is inked only on a dark band; 0.8 and 0.95 score the same
OCR_BOLD_STROKE = 1.3  # unvalidated; stroke this much wider than the page's usual is bold

# --- Column gutters (geometry/columns.py) ---
# "em" is the page's median word height. Every value was picked on the tuning half of a
# split by document (2026-12-24): 138 OmniDocBench and 92 olmOCR-bench pages for
# reading order, 76 FinTabNet and ICDAR-2013 pages for table rows kept whole. "intact"
# is the share of 940 gold paragraphs that come out uninterrupted; 0.985 as shipped.
GUTTER_MIN_WIDTH = 0.65  # em; 0.4 to 0.9 score the same, 1.0 loses real gutters
# Lines needed on each side. 3 scores the same; 6 scores 0.983 intact.
GUTTER_MIN_LINES = 4
# Median letters per line on each side. 16 drops intact to 0.974 (narrow columns);
# 9 or fewer cuts table label columns (858 -> 851 of 1,241 rows kept).
GUTTER_MIN_LETTERS = 12
# Digits / (digits + letters) on each side. 0.2 loses reference lists (intact 0.980).
GUTTER_MAX_DIGIT_SHARE = 0.3
# A gap wider than this (em) ends the line segment beside a gutter. 1 and 2 score the same.
GUTTER_SEGMENT_GAP = 1.0
# Rows closer than this (em, middle to middle) are one line plus its subscripts. Without
# it an equation-heavy two-column page stays whole (1 of 14 in the test paper); 0.5 to 0.9
# are within 2 olmOCR tests.
GUTTER_SUBROW_DISTANCE = 0.7
# Alternations between the two sides in drawing order, per line: columns are drawn one
# after the other, table rows across. 98% of true gutters are under 0.3.
GUTTER_MAX_SWITCHES = 0.3
# Above that, only long blocks of long lines count: a few producers do draw real columns
# line by line. Set on two text tables in the law and manual sets that 12 letters cut.
GUTTER_MIN_LINES_DRAWN_ACROSS = 12
GUTTER_MIN_LETTERS_DRAWN_ACROSS = 25
# Text tables: both sides restart at the same height after a paragraph gap (em), at least
# MIN_SHARED times and for at least SHARE of the gaps. Needs some alternation in drawing
# order too. Without the test 2 of 20 FinTabNet pages have a table cut in two.
GUTTER_PARAGRAPH_GAP = 0.5
GUTTER_GRID_MIN_SHARED = 2
GUTTER_GRID_SHARE = 0.6
GUTTER_GRID_MIN_SWITCHES = 0.15
# Cells per row before a detected table blocks gutters. Boxed two-column text is also
# reported as a table; with no such block 5 more ICDAR pages have a table cut.
GUTTER_TABLE_MIN_COLUMNS = 3
# Horizontal strokes this long (em) and this thin (points) end a gutter they cross.
# Ignoring them drops intact to 0.976.
GUTTER_MIN_RULE = 10.0
GUTTER_MAX_RULE_HEIGHT = 3.0
# A first or last row set off by this much blank space (em) is a running header or footer,
# not part of a column: 22 -> 3 of 281 end up inside the text flow. 0.6 to 1.5 are equal.
GUTTER_EDGE_GAP = 1.0
# Splits per page before the rest is left as it is: a crafted page with 1,000 stacked
# two-column sections took over 90 s.
GUTTER_MAX_SPLITS = 100

# --- Geometry detector ---
LINE_Y_TOLERANCE = 3.0          # words within this vertical gap share a line
PARAGRAPH_GAP_FACTOR = 1.6      # line gap > factor * line_height breaks a block
HEADER_SIZE_RATIO = 1.15        # font size > ratio * body median => header
# Rules on type and space for digital pages. Word F1 of headings on tuning pages, all together:
# papers 0.709 to 0.954, manuals 0.778 to 0.833, reports 0.435 to 0.503. Single values not swept.
HEADER_BOLD_RATIO = 0.999       # bold at the body size counts; 11.04 is not always 11.04
HEADER_SMALL_TOP = 5            # type sizes from the top of the page; above it, small bold is a running header
HEADER_ITALIC_MARKERS = ("italic", "oblique", "cmti", "-it")
HEADER_MAX_LINES = 3            # headers are short
HEADER_MAX_WORDS = 12           # a short all-bold line also counts as a header
HEADER_LONG_RATIO = 1.3         # unvalidated; over HEADER_MAX_WORDS words, a heading is at least this large
HEADER_MIN_LETTERS = 0.5        # unvalidated; share of letters among its characters
QUOTE_MIN_WORDS = 6             # unvalidated; a shorter quotation in large type is a title
HEADER_PLAIN_WORDS = 8          # unvalidated; a heading in plain body type over a paragraph
HEADER_PLAIN_WIDTH = 0.6        # unvalidated; of its column, at most
HEADER_PLAIN_BELOW = 0.8        # unvalidated; of its column, for the line under it
HEADER_PLAIN_GAP = 0.8          # unvalidated; line heights of space above it
HEADER_FACE_RATIO = 0.9         # report subheads in a different face measured 9–10 pt over 9.5–10 pt body
HEADER_FACE_GAP = 0.3           # gaps below report subheads start at 0.34 em, glossary entries at 0.2 em
HEADER_BODY_WORDS = 5           # shortest opening line below a changed face in narrow report columns
HEADER_DIRECTORY_NAMES = 3      # director lists have 5–6 names with initials per column
CAPTION_MAX_WORDS = 60          # unvalidated; small print under a picture
CAPTION_MAX_SIZE = 0.95         # unvalidated; of the body size
CAPTION_MAX_GAP = 2.0           # unvalidated; type sizes below the picture
CAPTION_MIN_DEPTH = 0.5         # 33 captions inside tuning figures began 69.3–98.2% down the frame
# Captions without a number, found by their place at a picture (_picture_captions). Word F1 of captions
# on reports: 0.065 to 0.468 (62 tuning pages), 0.029 to 0.511 (36 hidden ones). Single values not swept.
CAPTION_IMAGE_AREA = 0.003  # minimum page share for a separate raster picture
CAPTION_LINE_GAP = 0.8  # maximum gap in type sizes within a caption
CAPTION_TORN_GAP = 0.3  # type sizes to a longer run above or below, of which this is a torn piece (scans: captions 0.249 to 0.287)
CAPTION_SHORT_WORDS = 14  # maximum words in a body-face caption
CAPTION_COLUMN_WIDTH = 14  # narrow caption column in em
CAPTION_OVERHANG = 0.5  # fraction of caption width allowed past a photo
CAPTION_SIDE_WIDTH = 1.3  # maximum side caption width relative to the photo
CAPTION_CHART_DEPTH = 0.2  # top share of a plot that can contain its title
CAPTION_CHART_TICKS = 2  # minimum numeric labels to identify a plot
HEADER_MAX_WIDTH = 0.7          # unvalidated; of its column, for a heading in capitals of body size
HEADER_MIN_CAPITALS = 4         # unvalidated
HEADER_RUN_MAX_WORDS = 30       # unvalidated; more words in one style without a gap are a paragraph
# Font-weight markers that signal emphasis (headers), beyond plain "bold".
# "bx" fonts are the bold ones of LaTeX, whose names never say so. Headings of 100 papers
# (tuning pages): word F1 0.638 to 0.709.
BOLD_FONT_MARKERS = (
    "bold", "black", "heavy", "semibold", "medium", "-medi", "cmbx", "sfbx", "ecbx", "cmssbx",
)
HEADER_BOLD_BONUS = 0.05        # confidence bump for bold headers
GEOMETRY_CONFIDENCE_CEIL = 0.95
FIGURE_BACKGROUND_RATIO = 0.8   # unvalidated; share of the page above which a graphic is its background
FIGURE_MIN_AREA_RATIO = 0.03    # graphic cluster must cover >= this of page area
FIGURE_CLUSTER_GAP = 10.0       # merge graphic primitives within this gap
# Tuning plots have 10–20k marks. Bound both the 100k-mark stress case and
# the fixed-point pass (about 4,900 occupied 10pt cells on a full letter page).
FIGURE_CLUSTER_MAX_PRIMITIVES = 200_000
FIGURE_CLUSTER_MAX_CELLS = 10_000
FIGURE_STRIP_MAX_CHECKS = 1_000_000  # Bound containment work for marks inside header and footer strips.
# Tuning pages: column rules span 39% of page width, header tabs are 11pt
# tall and dotted side rules sit 9% of the page width from the edge.
FIGURE_RULE_SPAN = 0.35
FIGURE_HEADER_HEIGHT = 18.0
FIGURE_SIDE_MARGIN = 0.10
FIGURE_DOT_SPAN = 0.25  # dotted margin rule spans 32% of the tuning page
FIGURE_DOT_GAP = 3.0  # successive dots on the margin rule are about 2pt apart
FIGURE_PLOT_CURVES = 5000  # 6,800 curves behind ticks mistaken for tables on a tuning plot
# Tuning plot panels cover 1.6% each with 12–37pt gaps between panels.
FIGURE_PANEL_AREA = 0.01
FIGURE_PANEL_GAP = 40.0
# A numbered caption with no figure above it is looked for again (45 tuning papers, 62 of 261
# figures without a link before; scores in notes.md, Stage 74).
FIGURE_FRAME_AREA = 0.1  # share of the page a frame around a figure covers at least; 0.22 to 0.55 seen
FIGURE_FRAME_MAX_AREA = 0.9  # unvalidated; larger is the frame of the page
FIGURE_FRAME_MARKS = 3  # drawn marks inside such a frame
FIGURE_SEARCH_GAP = 65.0  # points between separated panels or the bottom panel and its caption
FIGURE_SEARCH_CURVES = 20  # minimum vector paths for caption-guided plot recovery
FIGURE_SEARCH_LIMIT = 8  # maximum caption searches per page to bound passes over marks
# Words on a graphic are its labels when hardly any of them stand in runs longer than
# LABEL_WORDS; otherwise the graphic is a coloured box behind prose.
FIGURE_MAX_AREA_RATIO = 0.6  # unvalidated; a larger one with words on it is a background
FIGURE_BAND_WIDTH = 0.8  # unvalidated; of the graphic, for a shape that is the shading of a row
FIGURE_LABEL_GAP = 1.0  # unvalidated; word heights between two labels on one row
FIGURE_AXIS_REACH = 2.5  # unvalidated; word heights from a plot to the numbers on its axes
FIGURE_LABEL_WORDS = 5  # unvalidated
# Without labels on figures (-1.0) OHR-Bench span MRR is 0.004 higher (p=0.009) and nothing else
# differs (run 51694415294). Kept, since the words of a chart are otherwise loose text.
FIGURE_MAX_PROSE_SHARE = 0.3  # unvalidated
FIGURE_MIN_CHUNK_WORDS = 5  # labels of a figure without a caption, to make a chunk; no effect
# on OHR-Bench or UDA retrieval (run 51694424501)
LABEL_MIN_PAIRS = 4  # Distinct labels with aligned values needed for a list.
LABEL_MARKED_SHARE = 0.65  # Fraction of paired labels with numbering, bullets or a final colon.
LABEL_SPLIT_GAP = 0.1  # of the word height; split words of the tuning term sheets are 0.04pt apart, spaces 5pt
LABEL_EDGE_PLAY = 2.5  # Points of horizontal drift allowed at the value edge.
LABEL_MIN_WIDTH = 0.22  # Minimum label column width as a fraction of page width.
LABEL_MAX_WIDTH = 0.72  # Rightmost value edge as a fraction of page width.
LABEL_ROW_PITCH = 1.7  # Line heights between independent, unmarked rows.
LABEL_VALUE_DELAY = 1.9  # Maximum line heights from label end to first value.
LABEL_BREAK = 4.5  # Line heights separating unrelated regions.
LABEL_EXTRA_GAP = 1.5  # Em of internal whitespace suggesting another column.
LABEL_MAX_LINES = 4  # Maximum lines of label text per pair.
LABEL_ODD_SHARE = 0.2  # Rows with a sign against a list: spaced-out or very long labels, code, late values.
LABEL_ALIGNED_SHARE = 0.8  # Minimum fraction of first value lines at the common edge.

TABLE_MIN_ROWS = 2
TABLE_BREAK_EDGE = 3.0  # points of drift between outer rules in consecutive report pages
TABLE_BREAK_TOP = 125.0  # points from the top, allowing for running heads up to 110 pt
TABLE_BREAK_DRAWN = 0.2  # share of the box that pictures may cover, for ticks and icons in cells
TABLE_BREAK_INSET = 0.04  # page height reserved for ruled mastheads and page borders
# extract_tables() is ruled-line based: on a partly-ruled table it returns only the
# ruled fragment. If the rendered grid holds less than this fraction of the words in
# the region, build the grid from the words instead.
TABLE_GRID_MIN_COVERAGE = 0.85
# Extra settings forwarded to pdfplumber find_tables()/extract_tables() (snap/join
# tolerance, etc.). Empty = pdfplumber defaults. A home for tuning the corpus reaches.
TABLE_SETTINGS: dict = {}
# --- Tables without a ruled grid (geometry/tables.py) ---
# Lengths are in median word heights. Chosen on the tuning half of FinTabNet (96 pages,
# 115 tables), ICDAR 2013 (146 pages, 101 tables) and 195 pages without a table. "F1" is
# cell adjacency inside the gold box, FinTabNet / ICDAR.
# A wider gap starts a new cell. F1 0.876 / 0.903; at 1.3 it is 0.872 / 0.889.
TABLE_CELL_GAP = 1.0
# Enough between two numbers, or on a column separator. At 0.25 F1 is 0.845 / 0.880.
TABLE_NARROW_GAP = 0.35
# Narrowest empty strip between two columns. At 0.5 F1 is 0.865 / 0.900.
TABLE_COLUMN_GAP = 0.2
# One cell per this many rows may cross a separator. With none, 0.874 / 0.892; with one
# per 10 rows, 0.876 / 0.903; per 5 rows, 0.879 / 0.913.
TABLE_ROWS_PER_CROSSING = 5
# With 4, recall on FinTabNet falls from 0.870 to 0.757. Two rows pass only with two
# full number columns.
TABLE_MIN_DATA_ROWS = 3
# Share of numbers that makes a column numeric. At 0.4 tables appear on 3 more of the
# pages without one; 0.8 changes nothing.
TABLE_NUMERIC_SHARE = 0.6
# Share of rows a column must fill. At 0.3 there are 5 more false tables, 0.7 gains none.
TABLE_COLUMN_FILL = 0.5
# Longest text, in characters, that can stand as a value ("Yes", "Level 2"). At 20 ICDAR
# precision falls from 0.897 to 0.882; at 6 FinTabNet precision falls from 0.662 to 0.649.
TABLE_SHORT_CELL = 12
# Rows without a value inside a table. At 1 tables break up: ICDAR recall 0.921, not 0.950.
TABLE_MAX_LABEL_ROWS = 3
# Largest step from row to row. ICDAR recall is 0.941 at 2.4, 0.950 at 3.2, 0.960 at 4.5.
TABLE_ROW_GAP = 4.5
# At 3 ICDAR recall is 0.941, not 0.950; 10 changes nothing.
TABLE_MAX_HEADER_ROWS = 6
# Largest step between the lines of one wrapped cell. At 1.2 F1 is 0.870 / 0.892.
TABLE_WRAP_PITCH = 1.4
# Header levels and tables of words, chosen on 160 images of tables from PubTabNet and
# FinTabNet, read once by OCR. "TEDS" is tree similarity, "spans" the F1 of merged cells;
# with the values here they are 0.876 and 0.600.
# How far a header may stand from the middle of the columns it covers. At 1.0 the same,
# at 2.5 TEDS 0.875 and spans 0.563.
TABLE_SPAN_PLAY = 1.5
# A header line is a level of its own when the step below it is this many times the step
# between the lines of one header. At 1.1 the same, at 1.5 TEDS 0.875 and spans 0.583.
TABLE_HEAD_SPACE = 1.25
# A gap in a header that parts two headers when it stands over a column separator. At 0.5
# TEDS 0.875 and spans 0.575, at 1.0 TEDS 0.875 and spans 0.603.
TABLE_HEAD_GAP = 0.7
# With both headers this close to the left edge of their columns, any gap parts them. From
# 0.1 to 0.5 TEDS moves by 0.0004.
TABLE_EDGE_PLAY = 0.25
# OCR reads "$" as "S": from there to the number at most. At 1.5 TEDS 0.873, at 0 0.871.
TABLE_CURRENCY_GAP = 3.0
# Rules that only shade bands leave cells with a bare "$", two numbers side by side, or
# this many numbers stacked. With this many such cells the grid comes from the words.
# End-to-end F1 on ICDAR: 0.902 at 3, 0.886 at 1, 0.872 without the check.
TABLE_MISRULED_CELLS = 3
# A table with horizontal rules only: rules of one width (points of play), and a blank strip
# between columns at least this wide (word heights) from the first rule to the last.
TABLE_BAND_PLAY = 5.0  # unvalidated
TABLE_RULE_GAP = 3.0  # points of horizontal separation between pieces of one rule
TABLE_BAND_GAP = 1.0  # unvalidated
TABLE_BOX_HEADER_GAP = 1.0  # em; the single boxed row on tables_real has 0.57 em above it
TABLE_CENTRE_PLAY = 0.5  # em; survey labels on tables_real drift by up to 0.37 em
# A table of words without numbers or rules: at least this many rows with every column
# filled. 3 and 6 score the same; without such tables TEDS is 0.833, not 0.876.
TABLE_WORD_ROWS = 4
# Narrowest blank strip between its columns. At 1.0 TEDS is 0.868, at 0.35 the same.
TABLE_WORD_GAP = 0.5
# Share of the cells that keep the left edge of their column. At 0.6 the same.
TABLE_WORD_ALIGNED = 0.8
# Forms
FORM_TEXT_SIZE = 11.0  # points, at most, for the text of a fillable field
FORM_GAP = 1.0  # unvalidated; word heights between two entries on one row
FORM_LABEL_WORDS = 8  # unvalidated
FORM_MIN_PAIRS = 3  # unvalidated; fewer "label: value" pairs on a page are ordinary prose
TABLE_NOTE_WORDS = 80  # unvalidated; in one footnote under a table
TABLE_NOTE_GAP = 2.0  # unvalidated; line heights between a table and its footnotes
WARNING_MAX_WORDS = 80  # unvalidated; a longer warning is a section of its own
# Slides: landscape pages with few words. Each becomes one chunk.
SLIDE_MIN_ASPECT = 1.2  # unvalidated; width over height
SLIDE_MAX_WORDS = 150  # unvalidated; median per page
SLIDE_MIN_WORDS = 8  # unvalidated; a slide with fewer opens the next one
# Finding table cells is quadratic in ruled-line intersections, so one 2 KB page with a
# 120x120 grid took 32 s. Above this many merged lines, or this many intersections, a page
# gets no table detection: its text is kept as text blocks and a warning is logged.
# The most measured on the 152 densest and random pages of OHR-Bench + FinanceBench
# (ranked over all 14,067 pages) is 1,817 intersections and 451 merged lines, both on
# 10-K tables, so 5,000 loses no table there.
TABLE_MAX_INTERSECTIONS = 5000
# Table chunk serialization: "plaintext" (space-joined rows, verbatim-substring
# friendly, benchmark default) or "keyvalue" (header: cell pairs per row, answerable
# for "what was X in Q3" lookups). [MEASURE — keyvalue likely needs table-targeted
# gold; the substring benchmark penalizes breaking cell adjacency]
TABLE_SERIALIZATION = "plaintext"
# Words before a table without a caption, up to its heading, that open its chunk: a table
# alone rarely says what it shows. Five OHR-Bench filings, 365 questions, every table in a
# chunk of its own, recall at 2,000 words with and without: region 0.758 and 0.661, page
# 0.868 and 0.853, span 0.619 and 0.612.
TABLE_CONTEXT_TOKENS = 40
# Split an oversized table into multiple row-segment chunks (repeating the header
# row) instead of emitting one chunk many times MAX_CHUNK_TOKENS. [MEASURE — ~neutral
# on arXiv, protective on financial docs]
TABLE_SPLIT_ROWS = True
TABLE_SPLIT_SLACK = 1.5  # unvalidated; a table this many times MAX_CHUNK_TOKENS is still kept whole
# Merge a table continued across a page break into one chunk: the last table on page
# N and the first on page N+1, when their column counts match and their x-extents
# align within MULTIPAGE_TABLE_X_TOLERANCE x page_width, are joined (a repeated header
# row dropped). [MEASURE — protective on reports/forms, ~neutral on arXiv]
MERGE_MULTIPAGE_TABLES = True
MULTIPAGE_TABLE_X_TOLERANCE = 0.1
# Universal caption markers in prose documents (not a layout assumption).
# The Indian words are figure, picture and table in Hindi, Tamil and Telugu.
CAPTION_PREFIX_PATTERN = (
    r"^\s*(figure|fig\.?|table|tab\.?|scheme|algorithm|chart|exhibit"
    r"|\u091a\u093f\u0924\u094d\u0930|\u0906\u0915\u0943\u0924\u093f"
    r"|\u0924\u093e\u0932\u093f\u0915\u093e|\u0938\u093e\u0930\u0923\u0940"
    r"|\u0baa\u0b9f\u0bae\u0bcd|\u0b85\u0b9f\u0bcd\u0b9f\u0bb5\u0ba3\u0bc8"
    r"|\u0c2a\u0c1f\u0c02|\u0c1a\u0c3f\u0c24\u0c4d\u0c30\u0c02|\u0c2a\u0c1f\u0c4d\u0c1f\u0c3f\u0c15)"
    r"\s*\.?\s*(?:\d+|[IVX]+\b)"
)

GEOMETRY_CONFIDENCE = {
    "text": 0.70,
    "header": 0.65,
    "table": 0.80,
    "figure": 0.60,
    "caption": 0.70,
}

# Drop running headers/footers and page numbers by cross-page repetition: a page's
# top-most or bottom-most line whose digit-normalized text repeats at nearly the same
# y on at least FURNITURE_MIN_PAGES pages is furniture, not content. Deterministic,
# document-global, no model. [MEASURE — noise removal, plausible
# retrieval gain and a definite doc.text/markdown quality gain]
STRIP_PAGE_FURNITURE = True
# Running headers and footers once per chunk. Without them OHR-Bench page Recall@5 falls
# from 0.907 to 0.896 (95 documents, run 51691973261).
RUNNING_TEXT_IN_CHUNKS = True
FURNITURE_MARGIN = 0.1  # unvalidated; share of the page height at the top and the bottom
FURNITURE_MIN_GAP = 1.0  # unvalidated; line heights between a lone page's text and its margins
FURNITURE_MAX_WORDS = 10  # unvalidated; on a lone page
FURNITURE_MAX_SIZE = 1.1  # unvalidated; times the usual line height, on a lone page
# Short PDFs, measured on the scan and digital tuning pages after text extraction.
FURNITURE_LONG_WORDS = 25  # word count of whole publication lines including issue and date; 21 on the slides
FURNITURE_MAX_LINES = 2  # wrapped publication details and page numbers on the tuning pages
FURNITURE_MIN_DIGITS = 2  # mixed-case running lines with folios such as 33 and 41
FURNITURE_NUMBERED_MARGIN = 0.135  # page height share reaching the numbered book and journal lines
FURNITURE_LINE_HEIGHT = 0.02  # page height share of small print when body text is sparse
FURNITURE_MASTHEAD_HEIGHT = 0.026  # page height share of dated magazine and all-caps book headers
FURNITURE_TITLE_INSET = 0.05  # report titles start 45–62 pt down, running lines 20–24 pt on 792 pt pages
FURNITURE_TITLE_SIZE = 0.018  # high-set display titles measured 15 pt on 792 pt pages
FURNITURE_FINE_PRINT = 0.01  # isolated running lines on picture pages measured 7 pt on 792 pt pages
FURNITURE_MIN_PAGES = 3
# A line at one height on this share of the pages is a running header whatever its size: on the
# tuning opinions with long tables, little body text is left to compare its size with.
FURNITURE_PAGE_SHARE = 0.5
FURNITURE_MANY_PAGES = 10  # enough on any document; one part of a long opinion can have its own header
FURNITURE_Y_TOLERANCE = 10.0    # points; lines within this share a repetition band

# --- Chunking ---
# MIN/MAX were chosen by sweeping both against the retrieval benchmark. Raw MRR
# climbs monotonically with chunk size all the way to MIN=600 (0.7584) — a
# containment metric always rewards handing the retriever more text — but that is
# fixed-window chunking wearing a hat, and it costs 59% more retrieved context than
# this setting for +0.027 MRR. 200/500 sits on the Pareto front: it beats every
# larger setting except 600/800 on MRR while staying cheaper to feed to an LLM.
# See notes.md "Stage 4" for the full grid.
# 100/250 (overlap 40) suits a retriever that fills a word budget instead of taking five
# chunks. Held-out questions with evidence on 2+ pages, 2,000 words: page recall 0.813 ->
# 0.889 on UDA-QA (n=127), region recall unchanged. At five chunks it loses 0.10 to 0.13
# all-evidence recall there, so it is not the default (notes.md Stage 40).
MAX_CHUNK_TOKENS = 500
SPLIT_BLOCK_WORDS = 0  # cut longer text blocks at line ends; 0 keeps every block whole
CHUNK_OVERLAP_TOKENS = 75  # tail words carried into next chunk on token-limit flush
HEADER_LEVELS = 3
# Section names of chunks from the PDF's own outline. On 64 papers not used for tuning, the right deepest
# section went from 0.734 to 0.952, a wrong one from 0.063 to 0.032 (publisher XML, notes.md Stage 73).
OUTLINE_SECTIONS = True
OUTLINE_MIN_ENTRIES = 4
OUTLINE_MIN_PRINTED = 0.5  # share of titles found on their pages; rejects "page425", file names
OUTLINE_MAX_TITLE = 300
OUTLINE_MAX_ENTRIES = 10000
OUTLINE_MAX_DEPTH = 32
OUTLINE_TAIL_SHARE = 0.4
# Rank header levels by (font size, bold) instead of font size alone, so a bold and a
# regular heading at the same size become different levels (bold above). Weight is a
# real depth signal the font-rank-only approach throws away. [MEASURE — changes only
# section-path metadata, not scored content, but off until measured]
HEADER_RANK_BY_WEIGHT = False
# Let an explicit section number ("3.2.1 Ablations") set the header's depth instead
# of its font-size rank. Font size is a proxy for depth; a section number *is* the
# depth, so where one exists there is nothing left to infer. Fixes documents that
# set every heading at one size, or distinguish levels by weight rather than size —
# a documented weakness of the font-rank-only approach. Deterministic, no model.
HEADER_NUMBERING_LEVELS = True
# A structural boundary (header/table/caption) only ends the running text chunk once
# it holds at least this many words. Below the floor the boundary is crossed and the
# buffer keeps accumulating, so a page of prose broken up by figures stays one chunk
# instead of becoming several stubs. 0 restores the pre-0.3 flush-on-every-boundary
# behaviour.
MIN_CHUNK_TOKENS = 200
# Tables and captions always emit their own chunk. When False they no longer *also*
# split the prose around them.
BREAK_TEXT_ON_TABLE = False
BREAK_TEXT_ON_CAPTION = False
# Write the header line into the body of the chunk it introduces, not only into
# section-path metadata. Without this, text that is laid out as a heading (titles,
# author lines, run-in headers) exists in no chunk and can never be retrieved.
INLINE_HEADER_TEXT = True
# Text after a references heading is a citation only if it reads like one: at least
# this many citation marks (year, initial, "[3]", page range, doi, venue word) per word.
# Text that reads otherwise stays in its section, because reading order can put a body after the
# heading. Measured 2026-12-24 on the text blocks of 5+ words under a references heading
# in 31 OHR-Bench/FinanceBench and 28 PMC page slices: citation blocks score 0.076 and
# up, body text 0.049 and down.
REFERENCE_MIN_CITATION_DENSITY = 0.06
# Emit bibliographies as chunk_type "references"; False drops them. Measured 2026-12-24
# (Actions run 51494846301 against 51494836150), region recall in 2,000 words, kept against
# dropped: OHR-Bench 0.786 / 0.772, its academic papers 0.610 / 0.529 (many of those
# questions ask about citations), UDA-QA 0.723 / 0.728, FinanceBench equal.
KEEP_REFERENCES = True
# Carry CHUNK_OVERLAP_TOKENS across structural boundaries too, not only across
# token-limit flushes. Measured (reports/ablations/08_overlap_on_boundary.json,
# 48 docs / 298 questions): MRR 0.7432 vs 0.7457, NDCG 0.7658 vs 0.7708, Recall
# 0.8826 vs 0.8859, Hit@1 identical — slightly worse on every metric that moved,
# at 86 more chunks and marginally more retrieved context. The intuition (a section
# opening loses the sentence before it) is real, but with MIN_CHUNK_TOKENS in place
# most boundaries are already crossed rather than cut, so the overlap mostly adds
# duplicated text that competes with its own source chunk. Off. See notes.md Stage 7.
# Measured again on public gold (Stage 40): no effect on held-out documents.
OVERLAP_ON_BOUNDARY = False

# --- Indexing / retrieval ---
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
# (query prefix, passage prefix) the model card requires; unlisted models take none.
EMBEDDING_PREFIXES = {
    "intfloat/e5-base-v2": ("query: ", "passage: "),
    "BAAI/bge-base-en-v1.5": ("Represent this sentence for searching relevant passages: ", ""),
}
COLLECTION_NAME = "docstruct"
RETRIEVAL_TOP_K = 5

# docstruct.rag(): BM25 with the usual constants, the ones the benchmark ran with.
BM25_K1 = 1.5
BM25_B = 0.75
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
# Enough to fill RAG_MAX_WORDS. Evidence found in 6,000 words on held-out FinanceBench and UDA: 0.388
# and 0.871 with 20 chunks, 0.603 and 0.924 with 100, 0.534 and 0.923 without the reranker.
RERANK_CANDIDATES = 100
# Held-out evidence within 6,000 words, word search to fusion: FinanceBench 0.534 to
# 0.670, UDA 0.923 to 0.983, TAT-DQA 0.978 to 0.980, OHR-Bench 0.848 to 0.845.
FUSION_CANDIDATES = 200
# rag() fills a word budget, so it wants smaller chunks than a retriever that takes five.
# Six sizes on four corpora, chosen on half the documents (notes.md Stage 45). On the other
# half, recall at 2,000 words, 200/500 -> these: page 0.725 -> 0.824 on MMLongBench-Doc,
# 0.824 -> 0.945 on UDA-QA, 0.424 -> 0.489 on FinanceBench; OHR-Bench region 0.861 -> 0.865.
RAG_CHUNKS = {"MIN_CHUNK_TOKENS": 50, "MAX_CHUNK_TOKENS": 150, "CHUNK_OVERLAP_TOKENS": 25,
              "SPLIT_BLOCK_WORDS": 50}
# 116 FinanceBench questions answered by an LLM: 64 and 65 correct (two graders) with 2,000
# words, 73 and 74 with 6,000 (+0.078 [+0.014, +0.145] by filing, notes.md Stage 46).
RAG_MAX_WORDS = 6000

# --- LLM (eval-only: Q&A generation + optional judge; never in the pipeline) ---
LLM_MODEL = "gpt-oss:120b"      # Ollama cloud, open-weights; override via DOCSTRUCT_LLM_MODEL
LLM_TIMEOUT = 120.0

# --- Benchmark / eval ---
QA_PER_DOC = 5                  # questions generated per document
# Characters of source text per gold-generation request. This is a *rate-limit*
# budget, not a context-window one: hosted providers meter tokens per minute far
# below the model's advertised context, and reject anything over the per-minute
# allowance outright. Longer documents are split into consecutive segments and the
# question budget spread across them.
#
# Measured in characters rather than words on purpose. Word count is a terrible
# token proxy for scientific PDFs: a 3,641-word segment of an equation-heavy paper
# tokenised to 12,228 tokens — 3.4 tokens/word, or under 2 characters per token —
# where ordinary prose runs nearer 1.3. Budgeting by words meant every dense
# document silently failed its whole request and lost its questions. At ~2 chars per
# token worst case this leaves headroom under a 12k/min limit.
QA_MAX_CHARS_PER_REQUEST = 14000
# Shortest gold answer span to accept, in words. A one- or two-word span ("DanceOPD")
# is contained by almost any chunk that mentions the topic, so it scores every tool
# alike and destroys the benchmark's ability to discriminate between them. Weaker
# generators drift toward exactly those spans regardless of the prompt, so the floor
# is enforced at validation rather than trusted to instruction-following.
QA_MIN_SPAN_WORDS = 6
# Completion budget per gold-generation request. Sized for a *reasoning* model:
# those spend most of the budget on hidden reasoning before emitting any JSON, so a
# budget sized for the answer alone comes back truncated mid-object — measured at
# 1500 tokens, gpt-oss:120b returned `finish_reason: length` and unparseable JSON
# every time, while 8000 completed cleanly.
#
# Lower it on a token-metered provider. Providers charge the *reserved* budget
# against the per-minute limit rather than the tokens actually produced, so a large
# reservation on a small allowance makes a request that can never succeed however
# long it waits.
QA_MAX_COMPLETION_TOKENS = 8000
# Seconds to wait before each gold-generation request. One segment of a paper is
# most of a free-tier minute's token allowance, so consecutive requests collide by
# construction; pacing up front is cheaper than a rejected request plus the
# provider's Retry-After, and it stops long runs from exhausting the retry ceiling
# in the middle of a document. Set to 0 for a provider with headroom.
QA_REQUEST_PACING_SECONDS = 20.0
BENCHMARK_TOP_K = 5
RELEVANCE_MIN_OVERLAP = 0.6     # token-overlap fallback when answer span isn't an exact substring
# Threshold for `region` relevance, used with page-region gold (FinanceBench).
# Higher than the span fallback on purpose: a 1.2k-character evidence block shares
# a long tail of common terms with any chunk from the same filing, so a lenient
# threshold marks half the document relevant and flattens the tools together.
# Swept 2026-08-16 on OHR-Bench, not FinanceBench: the sweep needs a corpus whose
# evidence is actually retrievable, and FinanceBench's is not (notes.md Stage 19).
# 3,558 questions, 7 tools, thresholds 0.1-1.0, re-scored offline from one run's
# dumped overlaps (reports/ohr_region_threshold_sweep.json), so chunking is identical
# at every point and the threshold is the only variable.
# A DocStruct variant places 1st at all ten thresholds, and {docstruct, docstruct_geo}
# hold the top two places at all ten. Margin over the best external tool is +0.045 to
# +0.062 MRR across 0.4-1.0. So the ranking does not depend on this number.
# Kept at 0.7, but read the value honestly: it is where our margin happens to peak
# (+0.0619). Below 0.4 every tool converges toward the 1.0 that 0.0 gives by
# definition, which is why the low end is uninformative rather than favourable.
RELEVANCE_REGION_MIN_OVERLAP = 0.7
# Hybrid retrieval (BM25 lexical + dense vector, fused by Reciprocal Rank Fusion)
RRF_K = 60                      # standard RRF constant
BM25_CANDIDATES = 20            # candidate pool per retriever before fusion


# --- Context-local reads (see the module docstring) ---
def _setting(name: str) -> property:
    defaults = globals()

    def read(_module):
        overrides = _overrides.get()
        return overrides[name] if name in overrides else defaults[name]

    def write(_module, value):
        defaults[name] = value

    return property(read, write)


_NAMES = frozenset(name for name in globals() if name.isupper() and not name.startswith("_"))
sys.modules[__name__].__class__ = type(
    "_Config", (types.ModuleType,), {name: _setting(name) for name in _NAMES}
)
