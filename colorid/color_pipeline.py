"""analyze_roi(): name the colors inside one region of a frame (ai/CLAUDE.md §4.3).

Two presets share one code path:

``preset="midterm"`` (Step C1) reproduces the midterm `color.analyze_zone` (the frozen
`color.py`): downsample to 64 px, median + Gaussian blur, BGR -> LAB, K-Means (K = 4),
name each cluster by Delta-E 76 against the 77-shade midterm palette, merge by family,
drop families below `min_share`. Call it as
``analyze_roi(frame, bbox, preset="midterm", white_balance="none", k=4, min_share=0.08)``.

``preset="v2"`` (Step C2, the default) adds one fix per midterm failure:

====  ==========================================  =========================================
 #    midterm failure                             v2 fix
====  ==========================================  =========================================
 1    orange box read as a yellow/beige color     white balance measured on the near-neutral
      under warm light                            pixels of the whole frame (white_balance.py)
 2    dark blue read as Black / Dark Gray         chroma-aware dark handling: a dark cluster
                                                  that still has chroma keeps its hue family
 3    navy logo split into Purple + Blue          expanded palette (CSS Navy / Dark Blue /
                                                  Royal Blue are Blue, the midterm palette
                                                  put them nearest Purple) and a shading
                                                  merge of same-hue neighbor families
 4    glass bottle read as Cyan + Blue            10 % inner crop, specular-glare mask and
      (background bleed)                          suppression of pixels that match the ring of
                                                  background just outside the box
 5    palette too coarse, 8 % cutoff hides        145-shade palette, adaptive K (2..5, by
      minor colors                                silhouette score), min_share 5 %
====  ==========================================  =========================================

The YOLOv8 bounding box replaces the midterm's Sampling Zone and background capture.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from colorid.palette import Palette, load_palette, rgb_to_lab
from colorid.types import BBox, ColorResult, ColorShare, rgb_to_hex, unknown_result
from colorid.white_balance import MODES as WB_MODES
from colorid.white_balance import apply_gains, estimate_gains, gray_world

MIDTERM_K = 4  # color.py --k default
MIDTERM_PALETTE = "colorid/palettes/midterm_colors.csv"
ANALYSIS_SIZE = 64  # ROI is downsampled so its longest side is this many px
MIN_PIXELS = 20  # fewer analysable pixels than this -> "Unknown" (midterm no_object rule)
MIN_CONTEXT_FRAC = 0.10  # WB is measured outside the box when at least 10 % of the frame is outside

PRESETS = ("midterm", "v2")
NEUTRAL_FAMILIES = frozenset({"Black", "Gray", "White"})

# ---- v2 tuning constants (documented in docs/sections/03_testing.md) ----
INNER_MARGIN = 0.10  # crop 10 % of the box width/height from every side
K_CANDIDATES = (2, 3, 4, 5)  # adaptive K range
FLAT_STD = 2.5  # LAB std below this -> one flat color, K = 1
SILHOUETTE_SAMPLES = 250
SPECULAR_V, SPECULAR_S = 253, 20  # HSV: clipped and unsaturated = specular glare
SPECULAR_MAX_FRAC = 0.15  # more than this is a white surface, not a highlight: keep it
RING_FRAC = 0.15  # background ring width, as a fraction of the box size
RING_MIN_SHARE = 0.20  # ring colors below this share are not "background"
BLEED_DE = 12.0  # ROI pixels within this Delta-E of a background color are bleed
BLEED_MIN_KEEP = 0.30  # keep everything if suppression would leave less than this
DARK_CHROMA = ((30.0, 8.0), (50.0, 14.0))  # (L* below, min chroma C*) for the dark rescue
RESCUE_L_WEIGHT = 0.5  # L* weight when re-matching a dark cluster to chromatic shades
SHADE_HUE_DEG = 30.0  # max hue difference for the shading merge
SHADE_MIN_CHROMA = 8.0
SHADE_NEIGHBORS = frozenset(
    {frozenset(p) for p in (("Blue", "Purple"), ("Blue", "Cyan"), ("Green", "Cyan"), ("Red", "Pink"))}
)


@dataclass(frozen=True)
class _Options:
    inner_margin: float
    mask_specular: bool
    suppress_bleed: bool
    chroma_rescue: bool
    shade_merge: bool
    frame_wb: bool  # measure white balance on the frame (v2) or the ROI (midterm)


_PRESET_OPTIONS = {
    "midterm": _Options(0.0, False, False, False, False, False),
    "v2": _Options(INNER_MARGIN, True, True, True, True, True),
}


# ---------------------------------------------------------------- image helpers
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


def _clip_box(img: np.ndarray, bbox: BBox | None) -> tuple[int, int, int, int] | None:
    """xyxy box clipped to the image; None if it has no area."""
    h, w = img.shape[:2]
    if bbox is None:
        return 0, 0, w, h
    try:
        x1, y1, x2, y2 = (int(round(float(v))) for v in bbox)
    except (TypeError, ValueError):
        return None
    x1, x2 = max(0, min(w, x1)), max(0, min(w, x2))
    y1, y2 = max(0, min(h, y1)), max(0, min(h, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _shrink(box: tuple[int, int, int, int], margin: float) -> tuple[int, int, int, int]:
    """Inner crop: remove ``margin`` of the size from every side (keeps at least 1 px)."""
    x1, y1, x2, y2 = box
    dx, dy = int((x2 - x1) * margin), int((y2 - y1) * margin)
    if x2 - x1 - 2 * dx < 1 or y2 - y1 - 2 * dy < 1:
        return box
    return x1 + dx, y1 + dy, x2 - dx, y2 - dy


def _context(img: np.ndarray, box: tuple[int, int, int, int] | None, max_px: int = 20000) -> np.ndarray:
    """Pixels to measure the light's cast on: the frame outside the box (so the object's own
    color is not mistaken for a cast), or the whole frame if too little is outside.
    Subsampled to about ``max_px`` pixels, returned as an (N, 1, 3) BGR image."""
    h, w = img.shape[:2]
    step = max(1, int(np.sqrt(h * w / max_px)))
    sub = img[::step, ::step]
    if box is None:
        return sub.reshape(-1, 1, 3)
    x1, y1, x2, y2 = box
    outside = np.ones(sub.shape[:2], bool)
    outside[-(-y1 // step) : -(-y2 // step), -(-x1 // step) : -(-x2 // step)] = False
    if outside.mean() < MIN_CONTEXT_FRAC:
        return sub.reshape(-1, 1, 3)
    return sub[outside].reshape(-1, 1, 3)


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


def _to_lab(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)


def _kmeans(pix: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic OpenCV K-Means (midterm settings). Returns (labels, centers)."""
    k = max(1, min(k, len(pix)))
    cv2.setRNGSeed(42)  # deterministic, as in the midterm
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0)
    _, labels, centers = cv2.kmeans(pix, k, None, criteria, 2, cv2.KMEANS_PP_CENTERS)
    return labels.flatten(), centers


# ---------------------------------------------------------------- v2 masks
def _specular_mask(small: np.ndarray) -> np.ndarray:
    """True where a pixel is specular glare (bright and unsaturated)."""
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    glare = (hsv[..., 2] >= SPECULAR_V) & (hsv[..., 1] <= SPECULAR_S)
    if glare.mean() > SPECULAR_MAX_FRAC:
        return np.zeros_like(glare)
    return glare


def _ring_colors(
    img: np.ndarray, box: tuple[int, int, int, int], gains: np.ndarray | None
) -> np.ndarray | None:
    """LAB colors (share >= RING_MIN_SHARE) of the background band just outside the box."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    rw = max(4, int(RING_FRAC * max(x2 - x1, y2 - y1)))
    ox1, oy1, ox2, oy2 = max(0, x1 - rw), max(0, y1 - rw), min(w, x2 + rw), min(h, y2 + rw)
    outer = img[oy1:oy2, ox1:ox2]
    mask = np.ones(outer.shape[:2], bool)
    mask[y1 - oy1 : y2 - oy1, x1 - ox1 : x2 - ox1] = False
    if mask.sum() < MIN_PIXELS:
        return None  # box fills the frame: no background visible
    step = max(1, int(np.sqrt(mask.sum() / 4000)))
    ring_bgr = outer[::step, ::step][mask[::step, ::step]]
    if gains is not None:
        ring_bgr = apply_gains(ring_bgr.reshape(-1, 1, 3), gains)
    ring = _preprocess_pixels(ring_bgr)
    if len(ring) < MIN_PIXELS:
        return None
    labels, centers = _kmeans(ring, 3)
    shares = np.bincount(labels, minlength=len(centers)) / len(labels)
    return centers[shares >= RING_MIN_SHARE]


def _preprocess_pixels(bgr_pixels: np.ndarray) -> np.ndarray:
    """(N, 3) uint8 BGR pixels -> (N, 3) float32 LAB."""
    return _to_lab(bgr_pixels.reshape(-1, 1, 3)).reshape(-1, 3).astype(np.float32)


# ---------------------------------------------------------------- v2 clustering
def _silhouette(pix: np.ndarray, labels: np.ndarray) -> float:
    """Mean silhouette coefficient (vectorized numpy, O(n^2) on a small sample)."""
    ks, lab_idx = np.unique(labels, return_inverse=True)
    if len(ks) < 2:
        return -1.0
    p = pix.astype(np.float32)
    sq = (p * p).sum(axis=1)
    d = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2.0 * (p @ p.T), 0.0))
    onehot = np.eye(len(ks), dtype=np.float32)[lab_idx]  # (n, k)
    sizes = onehot.sum(axis=0)  # (k,)
    sums = d @ onehot  # (n, k): total distance from each point to each cluster
    own = sizes[lab_idx] - 1  # other members of the point's own cluster
    a = np.where(own > 0, sums[np.arange(len(pix)), lab_idx] / np.maximum(own, 1), 0.0)
    mean_other = sums / sizes[None, :]
    mean_other[np.arange(len(pix)), lab_idx] = np.inf
    b = mean_other.min(axis=1)
    s = np.where(own > 0, (b - a) / np.maximum(np.maximum(a, b), 1e-9), 0.0)  # singleton: s = 0
    return float(s.mean())


def _adaptive_kmeans(pix: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """K-Means with K in K_CANDIDATES chosen by silhouette score (K = 1 for flat ROIs)."""
    if float(pix.std(axis=0).max()) < FLAT_STD:
        labels, centers = _kmeans(pix, 1)
        return labels, centers, 1
    rng = np.random.default_rng(0)
    idx = rng.choice(len(pix), size=min(SILHOUETTE_SAMPLES, len(pix)), replace=False)
    best = None
    for k in K_CANDIDATES:
        if k > len(pix):
            break
        labels, centers = _kmeans(pix, k)
        score = _silhouette(pix[idx], labels[idx])
        if best is None or score > best[0] + 1e-6:  # ties keep the smaller K
            best = (score, labels, centers, k)
    assert best is not None
    return best[1], best[2], best[3]


def _hue_deg(lab: np.ndarray) -> float:
    return float(np.degrees(np.arctan2(lab[2], lab[1])))


def _chroma(lab: np.ndarray) -> float:
    return float(np.hypot(lab[1], lab[2]))


def _name_cluster(center: np.ndarray, pal: Palette, rescue: bool) -> int:
    """Palette index for a cluster center, with the v2 chroma-aware dark rescue."""
    idx, _ = pal.nearest(center)
    if not rescue or pal.families[idx] not in NEUTRAL_FAMILIES:
        return idx
    L, c = float(center[0]), _chroma(center)
    if not any(L < l_max and c >= c_min for l_max, c_min in DARK_CHROMA):
        return idx
    chromatic = np.array([f not in NEUTRAL_FAMILIES for f in pal.families])
    w = np.array([RESCUE_L_WEIGHT, 1.0, 1.0], np.float32)
    d = np.linalg.norm((pal.lab - center.reshape(1, 3)) * w, axis=1)
    d[~chromatic] = np.inf
    return int(np.argmin(d))


def _merge_shading(centers: np.ndarray, counts: np.ndarray, fams: list[str]) -> list[str]:
    """Relabel a smaller cluster with a bigger one's family when they differ only by shading."""
    out = list(fams)
    order = np.argsort(-counts)
    for pos, i in enumerate(order):
        for j in order[:pos]:  # every j here is larger than i
            pair = frozenset((out[i], out[j]))
            if pair not in SHADE_NEIGHBORS:
                continue
            if min(_chroma(centers[i]), _chroma(centers[j])) < SHADE_MIN_CHROMA:
                continue
            dh = abs(_hue_deg(centers[i]) - _hue_deg(centers[j])) % 360.0
            if min(dh, 360.0 - dh) <= SHADE_HUE_DEG:
                out[i] = out[j]
                break
    return out


# ---------------------------------------------------------------- public API
def _resolve_k(k: int | str) -> int | None:
    """Fixed K, or None for adaptive K."""
    if isinstance(k, str):
        if k != "auto":
            raise ValueError(f"k must be an int or 'auto', got {k!r}")
        return None
    return int(k)


def analyze_roi(
    frame: np.ndarray,
    bbox: BBox | None = None,
    *,
    white_balance: str = "grayworld",
    k: int | str = "auto",
    min_share: float = 0.05,
    palette: Palette | None = None,
    preset: str = "v2",
) -> ColorResult:
    """Name the dominant and secondary colors of ``frame[bbox]``.

    Args:
        frame: BGR image (uint8; grayscale and BGRA are converted).
        bbox: (x1, y1, x2, y2) in absolute pixels; ``None`` analyses the whole frame.
            Boxes are clipped to the frame.
        white_balance: "none", "grayworld" or "whitepatch". In the v2 preset the cast is
            measured on the whole frame and applied to the ROI; the result reports "none"
            when it could not be measured.
        k: number of K-Means clusters, or "auto" (v2: silhouette-selected 2..5; midterm: 4).
        min_share: families below this fraction (0-1) are dropped and the rest renormalized.
        palette: palette to name colors with; defaults to ``colorid/palettes/colors.csv``
            (v2) or ``colorid/palettes/midterm_colors.csv`` (midterm).
        preset: "v2" (all Step C2 fixes) or "midterm" (Step C1 baseline behavior).

    Returns:
        A ColorResult. An empty, out-of-frame or tiny ROI gives family "Unknown"; it never raises
        for bad image data (invalid ``white_balance``/``k``/``preset`` arguments raise ValueError).
    """
    if preset not in PRESETS:
        raise ValueError(f"preset must be one of {PRESETS}, got {preset!r}")
    if white_balance not in WB_MODES:
        raise ValueError(f"white_balance must be one of {WB_MODES}, got {white_balance!r}")
    fixed_k = _resolve_k(k)
    opt = _PRESET_OPTIONS[preset]
    if fixed_k is None and preset == "midterm":
        fixed_k = MIDTERM_K

    img = _to_bgr_uint8(frame)
    if img is None:
        return unknown_result(white_balance)
    box = _clip_box(img, bbox)
    if box is None:
        return unknown_result(white_balance)
    full_box = box  # the detector's box: the background ring lies just outside it
    box = _shrink(box, opt.inner_margin)
    x1, y1, x2, y2 = box
    roi = img[y1:y2, x1:x2]

    wb_used, gains = white_balance, None
    if opt.frame_wb:
        gains = estimate_gains(_context(img, full_box if bbox is not None else None), white_balance)
        if gains is None:
            wb_used = "none"
        else:
            roi = apply_gains(roi, gains)
    elif white_balance != "none":
        roi = gray_world(roi)  # midterm: plain gray-world on the zone

    small = _preprocess(roi)
    if small.shape[0] * small.shape[1] < MIN_PIXELS:
        return unknown_result(wb_used, roi_pixels=small.shape[0] * small.shape[1])

    lab = _to_lab(small)
    valid = np.ones(small.shape[:2], bool)
    if opt.mask_specular:
        valid &= ~_specular_mask(small)
    if opt.suppress_bleed and bbox is not None:
        bg = _ring_colors(img, full_box, gains)
        if bg is not None and len(bg):
            d = np.linalg.norm(lab[:, :, None, :] - bg[None, None, :, :], axis=3).min(axis=2)
            keep = valid & (d >= BLEED_DE)
            if keep.sum() >= BLEED_MIN_KEEP * valid.sum():
                valid = keep

    n_pix = int(valid.sum())
    if n_pix < MIN_PIXELS:
        return unknown_result(wb_used, roi_pixels=n_pix)
    pix_lab = lab[valid].astype(np.float32)
    pix_bgr = small[valid].astype(np.float32)

    if fixed_k is None:
        labels, centers, kk = _adaptive_kmeans(pix_lab)
    else:
        labels, centers = _kmeans(pix_lab, fixed_k)
        kk = len(centers)
    total = float(len(pix_lab))

    if palette is not None:
        pal = palette
    else:
        pal = load_palette(MIDTERM_PALETTE) if preset == "midterm" else load_palette()
    counts = np.bincount(labels, minlength=len(centers))
    shade_idx = [_name_cluster(centers[ci], pal, opt.chroma_rescue) for ci in range(len(centers))]
    fams = [pal.families[i] for i in shade_idx]
    if opt.shade_merge:
        fams = _merge_shading(centers, counts, fams)

    merged: dict[str, dict] = {}
    for ci in range(len(centers)):
        cnt = int(counts[ci])
        if cnt == 0:
            continue
        e = merged.setdefault(fams[ci], {"count": 0, "bgr_sum": np.zeros(3), "shade": "", "best": 0})
        e["count"] += cnt
        e["bgr_sum"] += pix_bgr[labels == ci].mean(axis=0) * cnt
        if cnt > e["best"] and pal.families[shade_idx[ci]] == fams[ci]:
            e["best"], e["shade"] = cnt, pal.names[shade_idx[ci]]  # family shade = its largest cluster's

    shares = []
    for fam, e in merged.items():
        b, g, r = e["bgr_sum"] / e["count"]
        rgb = (int(round(r)), int(round(g)), int(round(b)))
        shade = e["shade"] or _nearest_shade_in_family(rgb, fam, pal)
        shares.append(ColorShare(shade, fam, 100.0 * e["count"] / total, rgb, rgb_to_hex(rgb)))
    shares.sort(key=lambda s: s.percent, reverse=True)

    kept = [s for s in shares if s.percent >= 100.0 * min_share] or shares[:1]
    norm = sum(s.percent for s in kept)
    for s in kept:
        s.percent = 100.0 * s.percent / norm

    return ColorResult(
        dominant=kept[0],
        secondary=kept[1:],
        k_used=kk,
        white_balance=wb_used,
        roi_pixels=n_pix,
    )


def _nearest_shade_in_family(rgb: tuple[int, int, int], family: str, pal: Palette) -> str:
    """Nearest shade name among one family's shades (used after a relabel)."""
    lab = rgb_to_lab(np.array(rgb))[0]
    d = np.linalg.norm(pal.lab - lab.reshape(1, 3), axis=1)
    d[np.array([f != family for f in pal.families])] = np.inf
    return pal.names[int(np.argmin(d))]
