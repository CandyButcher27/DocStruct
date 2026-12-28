"""Core data model for the DocStruct pipeline.

All structures are plain dataclasses (no Pydantic) so they serialize with
``dataclasses.asdict`` and stay dependency-free. Coordinates use a **top-left**
origin: ``y0`` is the top edge, ``y1`` the bottom edge, and ``y`` increases
downward (matching pdfplumber's ``top``/``bottom``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

# "furniture" is a running header, footer or page number: kept as a block, never in a chunk.
Label = Literal["text", "header", "table", "figure", "caption", "furniture"]


@dataclass
class BoundingBox:
    """Axis-aligned box in top-left page coordinates."""

    x0: float
    y0: float
    x1: float
    y1: float
    page_width: float
    page_height: float

    @property
    def area(self) -> float:
        return max(0.0, self.x1 - self.x0) * max(0.0, self.y1 - self.y0)

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)


@dataclass
class Proposal:
    """A region candidate from the geometry detector."""

    label: Label
    confidence: float
    bbox: BoundingBox
    page_num: int
    proposal_id: str
    reading_order: int = -1  # position in the page's text flow; -1 for tables and figures
    label_grid: list[list[str]] | None = None
    ruled_edges: list[float] | None = None
    continues_table: bool = False


@dataclass
class ConfidenceBreakdown:
    """Raw detector confidence plus the scaled final score."""

    geometry_score: float
    final: float


@dataclass
class Block:
    """A reading-ordered layout region."""

    bbox: BoundingBox
    label: Label
    confidence: ConfidenceBreakdown
    page_num: int
    block_id: str
    reading_order: int = -1
    caption_target_id: str | None = None
    text: str | None = None
    table_data: list[list[str]] | None = None
    font_size: float | None = None
    is_bold: bool | None = None
    # Every part of a block that goes on over a page break, the first one included:
    # {"page": 0-based page, "bbox": [x0, y0, x1, y1], "lines": lines of text}.
    parts: list[dict] | None = None
    # Cells of ``table_data`` over more than one place: {"row", "column", "rows", "columns"}.
    # The other places they cover hold "".
    table_spans: list[dict] | None = None
    header_rows: int | None = None  # rows at the top of ``table_data`` that are the head

    @property
    def is_label_table(self) -> bool:
        return self.table_data is not None and self.header_rows == 0 and self.table_spans is None

    @property
    def last_page(self) -> int:
        return self.parts[-1]["page"] if self.parts else self.page_num


@dataclass
class SectionPath:
    """Up to three levels of section hierarchy for a chunk."""

    h1: str | None = None
    h2: str | None = None
    h3: str | None = None


@dataclass
class Chunk:
    """A retrieval-ready unit with section-hierarchy metadata."""

    chunk_id: str
    chunk_type: Literal["text", "table", "figure_caption", "figure", "abstract", "references"]
    content: str
    section_path: SectionPath
    page_num: int
    reading_order: int
    source_block_ids: list[str]
    metadata: dict
    page_end: int | None = None  # last page the text comes from; page_num is the first
