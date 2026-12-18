"""ColorShare, ColorResult, Detection dataclasses (ai/CLAUDE.md §4.3).

These are the shared data types passed between the color pipeline
(`colorid.color_pipeline.analyze_roi`), the smoother and `inference.py`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

BBox = tuple[int, int, int, int]  # (x1, y1, x2, y2) absolute pixels, xyxy

UNKNOWN = "Unknown"


@dataclass
class ColorShare:
    """One named color and its share of the analysed ROI pixels."""

    shade: str  # fine name from palettes/colors.csv, e.g. "Burnt Orange"
    family: str  # one of the 13 midterm simple names, e.g. "Orange"
    percent: float  # 0-100, share of ROI foreground pixels
    rgb: tuple[int, int, int]
    hex: str  # "#RRGGBB"


@dataclass
class ColorResult:
    """Color analysis of one ROI: dominant color plus secondary colors."""

    dominant: ColorShare
    secondary: list[ColorShare] = field(default_factory=list)  # sorted by percent desc
    k_used: int = 0
    white_balance: str = "none"  # "none" | "grayworld" | "whitepatch"
    roi_pixels: int = 0

    @property
    def shares(self) -> list[ColorShare]:
        """Dominant followed by the secondary colors."""
        return [self.dominant, *self.secondary]

    @property
    def is_unknown(self) -> bool:
        """True when no color could be measured (empty or tiny ROI)."""
        return self.dominant.family == UNKNOWN


@dataclass
class Detection:
    """One detected object with its (optional) color analysis."""

    class_id: int
    class_name: str
    conf: float  # 0-1
    bbox: BBox
    track_id: Optional[int] = None  # noqa: UP045 - keep the §4.3 contract spelling
    color: Optional[ColorResult] = None  # noqa: UP045


def unknown_result(white_balance: str = "none", roi_pixels: int = 0) -> ColorResult:
    """ColorResult returned when an ROI cannot be analysed (never an exception)."""
    return ColorResult(
        dominant=ColorShare(shade=UNKNOWN, family=UNKNOWN, percent=0.0, rgb=(0, 0, 0), hex="#000000"),
        secondary=[],
        k_used=0,
        white_balance=white_balance,
        roi_pixels=roi_pixels,
    )


def rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    """(R, G, B) 0-255 -> "#RRGGBB"."""
    r, g, b = (int(max(0, min(255, round(float(v))))) for v in rgb)
    return f"#{r:02X}{g:02X}{b:02X}"
