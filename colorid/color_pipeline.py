"""analyze_roi(): name the colors inside one region of a frame (ai/CLAUDE.md §4.3).

Step C1 is a behavior-preserving refactor of the midterm `color.analyze_zone`
(the Sampling Zone analysis in `color.py`, which stays frozen):

1. downsample the ROI so its longest side is 64 px (INTER_AREA)
2. median blur 3x3, then Gaussian blur 5x5
3. BGR -> CIE-LAB (float)
4. K-Means in LAB (OpenCV, K-Means++ init, RNG seed 42, 2 attempts)
5. name each cluster centre by Delta-E 76 to the palette, merge clusters by family
6. drop families below `min_share` and renormalize (the midterm hid colors < 8 %)

The YOLOv8 bounding box replaces the midterm's Sampling Zone and its background
subtraction, so neither is ported. Calling
``analyze_roi(frame, bbox, white_balance="none", k=4, min_share=0.08)`` gives
the midterm's names and percentages. Step C2 changes the defaults and adds the
fixes for the midterm failure cases.
"""

from __future__ import annotations

import cv2
import numpy as np

from colorid.palette import Palette, load_palette
from colorid.types import BBox, ColorResult, ColorShare, rgb_to_hex, unknown_result
from colorid.white_balance import apply_white_balance

MIDTERM_K = 4  # color.py --k default
ANALYSIS_SIZE = 64  # ROI is downsampled so its longest side is this many px
MIN_PIXELS = 20  # fewer analysable pixels than this -> "Unknown" (midterm no_object rule)


def _to_bgr_uint8(frame: np.ndarray) -> np.ndarray | None:
    """Coerce a frame to a 3-channel BGR uint8 array, or None if impossible."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        return None
    img = frame
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    elif img.ndim != 3 or img.shape[2] != 3:
        return None
    return img


def _crop(img: np.ndarray, bbox: BBox | None) -> np.ndarray | None:
    """Crop an xyxy box, clipped to the image; None if the box has no area."""
    if bbox is None:
        return img
    h, w = img.shape[:2]
    try:
        x1, y1, x2, y2 = (int(round(float(v))) for v in bbox)
    except (TypeError, ValueError):
        return None
    x1, x2 = max(0, min(w, x1)), max(0, min(w, x2))
    y1, y2 = max(0, min(h, y1)), max(0, min(h, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return img[y1:y2, x1:x2]


def _preprocess(roi: np.ndarray) -> np.ndarray:
    """Midterm step (a): downsample + median + Gaussian blur."""
    h, w = roi.shape[:2]
    scale = ANALYSIS_SIZE / float(max(h, w))
    if scale < 1.0:
        size = (max(1, int(w * scale)), max(1, int(h * scale)))
        small = cv2.resize(roi, size, interpolation=cv2.INTER_AREA)
    else:
        small = roi.copy()
    small = cv2.medianBlur(small, 3)
    return cv2.GaussianBlur(small, (5, 5), 0)


def _resolve_k(k: int | str) -> int:
    if isinstance(k, str):
        if k != "auto":
            raise ValueError(f"k must be an int or 'auto', got {k!r}")
        return MIDTERM_K  # C1: 'auto' = midterm K; C2 adds silhouette-based selection
    return int(k)


def analyze_roi(
    frame: np.ndarray,
    bbox: BBox | None = None,
    *,
    white_balance: str = "grayworld",
    k: int | str = "auto",
    min_share: float = 0.05,
    palette: Palette | None = None,
) -> ColorResult:
    """Name the dominant and secondary colors of ``frame[bbox]``.

    Args:
        frame: BGR image (uint8; grayscale and BGRA are converted).
        bbox: (x1, y1, x2, y2) in absolute pixels; ``None`` analyses the whole frame.
            Boxes are clipped to the frame.
        white_balance: "none" or "grayworld" (applied to the ROI only).
        k: number of K-Means clusters, or "auto".
        min_share: families below this fraction (0-1) are dropped and the rest renormalized.
        palette: palette to name colors with; defaults to ``colorid/palettes/colors.csv``.

    Returns:
        A ColorResult. An empty, out-of-frame or tiny ROI gives family "Unknown"; it never raises
        for bad image data (invalid ``white_balance``/``k`` arguments do raise ValueError).
    """
    kk = _resolve_k(k)
    img = _to_bgr_uint8(frame)
    if img is None:
        return unknown_result(white_balance)
    roi = _crop(img, bbox)
    if roi is None or roi.size == 0:
        return unknown_result(white_balance)

    roi = apply_white_balance(roi, white_balance)
    small = _preprocess(roi)
    n_pix = small.shape[0] * small.shape[1]
    if n_pix < MIN_PIXELS:
        return unknown_result(white_balance, roi_pixels=n_pix)

    lab = cv2.cvtColor(small.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    pix_lab = lab.reshape(-1, 3).astype(np.float32)
    pix_bgr = small.reshape(-1, 3).astype(np.float32)

    kk = max(1, min(kk, len(pix_lab)))
    cv2.setRNGSeed(42)  # deterministic, as in the midterm
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0)
    _, labels, centers = cv2.kmeans(pix_lab, kk, None, criteria, 2, cv2.KMEANS_PP_CENTERS)
    labels = labels.flatten()
    total = float(len(pix_lab))

    pal = palette if palette is not None else load_palette()
    merged: dict[str, dict] = {}
    for ci in range(kk):
        members = labels == ci
        cnt = int(members.sum())
        if cnt == 0:
            continue
        idx, _ = pal.nearest(centers[ci])
        fam = pal.families[idx]
        e = merged.setdefault(fam, {"count": 0, "bgr_sum": np.zeros(3), "shade": pal.names[idx], "best": 0})
        e["count"] += cnt
        e["bgr_sum"] += pix_bgr[members].mean(axis=0) * cnt
        if cnt > e["best"]:  # the family's shade = shade of its largest cluster
            e["best"], e["shade"] = cnt, pal.names[idx]

    shares = []
    for fam, e in merged.items():
        b, g, r = e["bgr_sum"] / e["count"]
        rgb = (int(round(r)), int(round(g)), int(round(b)))
        shares.append(ColorShare(e["shade"], fam, 100.0 * e["count"] / total, rgb, rgb_to_hex(rgb)))
    shares.sort(key=lambda s: s.percent, reverse=True)

    kept = [s for s in shares if s.percent >= 100.0 * min_share] or shares[:1]
    norm = sum(s.percent for s in kept)
    for s in kept:
        s.percent = 100.0 * s.percent / norm

    return ColorResult(
        dominant=kept[0],
        secondary=kept[1:],
        k_used=kk,
        white_balance=white_balance,
        roi_pixels=n_pix,
    )
