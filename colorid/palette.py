"""Named-color palette: load_palette(), nearest_color() (ai/CLAUDE.md §4.3).

The palette lives in `colorid/palettes/colors.csv` with the columns
`name,family,r,g,b,hex,source`. In Step C1 it holds exactly the 77 shades of the
midterm `color.py` PALETTE, each mapped to one of the 13 midterm simple names.

Color distance is Euclidean distance in CIE-LAB (Delta-E 76), computed with the
same OpenCV float conversion as the midterm (L 0-100, a/b about -128..127).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

DEFAULT_CSV = "colorid/palettes/colors.csv"
_REPO_ROOT = Path(__file__).resolve().parents[1]

# The 13 midterm simple names (color.py PALETTE families), in palette order.
FAMILIES: tuple[str, ...] = (
    "Black", "Gray", "White", "Red", "Orange", "Yellow", "Brown",
    "Beige", "Pink", "Green", "Cyan", "Blue", "Purple",
)


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Nx3 RGB (0-255) -> Nx3 float32 LAB, identical to the midterm conversion."""
    arr = np.asarray(rgb, dtype=np.float32).reshape(-1, 1, 3) / 255.0
    bgr = np.ascontiguousarray(arr[..., ::-1])
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).reshape(-1, 3)


@dataclass(frozen=True)
class Palette:
    """Named shades with their family, RGB and precomputed LAB values."""

    names: tuple[str, ...]
    families: tuple[str, ...]
    rgb: np.ndarray  # (N, 3) uint8
    lab: np.ndarray  # (N, 3) float32
    sources: tuple[str, ...]

    def __len__(self) -> int:
        return len(self.names)

    def nearest(self, lab: tuple[float, float, float] | np.ndarray) -> tuple[int, float]:
        """Index of the nearest shade and its Delta-E 76 distance."""
        vec = np.asarray(lab, dtype=np.float32).reshape(1, 3)
        dists = np.linalg.norm(self.lab - vec, axis=1)
        i = int(np.argmin(dists))
        return i, float(dists[i])


def _resolve(csv_path: str | Path) -> Path:
    p = Path(csv_path)
    if not p.is_absolute() and not p.exists():
        p = _REPO_ROOT / p  # repo-relative default works from any working directory
    return p


@lru_cache(maxsize=8)
def _load(path: str) -> Palette:
    names: list[str] = []
    families: list[str] = []
    rgb: list[tuple[int, int, int]] = []
    sources: list[str] = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fam = row["family"].strip()
            if fam not in FAMILIES:
                raise ValueError(f"{path}: shade {row['name']!r} has unknown family {fam!r}")
            names.append(row["name"].strip())
            families.append(fam)
            rgb.append((int(row["r"]), int(row["g"]), int(row["b"])))
            sources.append(row.get("source", "").strip())
    if not names:
        raise ValueError(f"{path}: palette is empty")
    rgb_arr = np.array(rgb, dtype=np.uint8)
    return Palette(tuple(names), tuple(families), rgb_arr, rgb_to_lab(rgb_arr), tuple(sources))


def load_palette(csv_path: str = DEFAULT_CSV) -> Palette:
    """Load (and cache) a palette CSV. Relative paths resolve from the CWD, then the repo root."""
    return _load(str(_resolve(csv_path)))


def nearest_color(lab: tuple[float, float, float], palette: Palette) -> tuple[str, str]:
    """Nearest palette shade to a LAB color, as (shade, family)."""
    i, _ = palette.nearest(lab)
    return palette.names[i], palette.families[i]
