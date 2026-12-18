"""colorid: color identification package (refactored + improved midterm pipeline).

Public API (ai/CLAUDE.md §4.3)::

    from colorid import analyze_roi, load_palette, nearest_color, EMASmoother
    from colorid import ColorShare, ColorResult, Detection, BBox
"""

from colorid.color_pipeline import analyze_roi
from colorid.palette import FAMILIES, Palette, load_palette, nearest_color
from colorid.smoothing import EMASmoother
from colorid.types import BBox, ColorResult, ColorShare, Detection

__all__ = [
    "FAMILIES",
    "BBox",
    "ColorResult",
    "ColorShare",
    "Detection",
    "EMASmoother",
    "Palette",
    "analyze_roi",
    "load_palette",
    "nearest_color",
]
