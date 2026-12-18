"""White balance for the color pipeline.

Modes (the ``white_balance`` argument of `analyze_roi`):

- ``"none"``: leave the pixels unchanged.
- ``"grayworld"``: gray-world, but estimated only from the *near-neutral* pixels of a
  reference image (the whole frame around the detection box): the least-saturated 20 %
  of its pixels, with the saturation cutoff clamped to [0.25, 0.60]. Plain gray-world, the
  midterm's ``w`` key, assumes the average color is gray, so on a box that is mostly one
  color (an orange carton) it pushes that color toward gray. Using only low-saturation
  pixels (walls, tables, paper, white labels) measures the light's color cast instead,
  which is the cast behind midterm failure 1.
- ``"whitepatch"``: scale each channel so the bright end of the near-neutral pixels
  (99th percentile) becomes white.

If the reference has too few near-neutral pixels, the cast cannot be measured, so no
correction is applied and the mode reported is ``"none"``. Channel gains are clamped to
``[GAIN_MIN, GAIN_MAX]`` so a bad estimate cannot repaint the object.

`gray_world` is kept unchanged from the midterm for the ``preset="midterm"`` baseline.
"""

from __future__ import annotations

import cv2
import numpy as np

MODES = ("none", "grayworld", "whitepatch")

NEUTRAL_SAT_FLOOR = 0.25  # a pixel with HSV saturation (0-1) at or below this is always near-neutral
NEUTRAL_SAT_CEIL = 0.60  # ... and above this never is
NEUTRAL_PERCENTILE = 20  # in between: the least-saturated 20 % of the frame count as near-neutral
NEUTRAL_V_MIN = 40  # ignore very dark pixels (noise, no color information)
NEUTRAL_V_MAX = 250  # ignore clipped pixels (they hide the cast)
MIN_NEUTRAL_FRAC = 0.05  # need at least 5 % near-neutral pixels to trust the estimate
GAIN_MIN, GAIN_MAX = 0.6, 1.6


def gray_world(img: np.ndarray) -> np.ndarray:
    """Gray-world white balance: scale channels so their means are equal (midterm port)."""
    sample = img[::8, ::8].reshape(-1, 3).astype(np.float32)
    means = np.maximum(sample.mean(axis=0), 1e-3)
    gain = means.mean() / means
    out = img.astype(np.float32) * gain.reshape(1, 1, 3)
    return np.clip(out, 0, 255).astype(np.uint8)


def _neutral_pixels(ref: np.ndarray, max_samples: int = 20000) -> np.ndarray:
    """Near-neutral BGR pixels of ``ref`` (H x W x 3) as an (N, 3) float32 array (N may be 0)."""
    sample = ref.reshape(-1, 1, 3)
    if len(sample) > max_samples:
        sample = sample[:: len(sample) // max_samples + 1]
    sample = np.ascontiguousarray(sample)
    hsv = cv2.cvtColor(sample, cv2.COLOR_BGR2HSV)
    s = hsv[..., 1].astype(np.float32) / 255.0
    v = hsv[..., 2]
    usable = (v >= NEUTRAL_V_MIN) & (v <= NEUTRAL_V_MAX)
    if not usable.any():
        return np.zeros((0, 3), np.float32)
    # A strong cast (or the camera's own auto white balance) tints gray walls, so the
    # cutoff adapts to the frame: its least-saturated pixels, within [FLOOR, CEIL].
    s_max = float(np.clip(np.percentile(s[usable], NEUTRAL_PERCENTILE), NEUTRAL_SAT_FLOOR, NEUTRAL_SAT_CEIL))
    keep = usable & (s <= s_max)
    if keep.sum() < MIN_NEUTRAL_FRAC * keep.size:
        return np.zeros((0, 3), np.float32)
    return sample[keep].astype(np.float32)


def estimate_gains(ref: np.ndarray, mode: str) -> np.ndarray | None:
    """Per-channel BGR gains for ``mode`` estimated from ``ref``; None if not measurable."""
    if mode == "none":
        return None
    if mode not in MODES:
        raise ValueError(f"white_balance must be one of {MODES}, got {mode!r}")
    pix = _neutral_pixels(ref)
    if len(pix) == 0:
        return None
    if mode == "grayworld":
        means = np.maximum(pix.mean(axis=0), 1e-3)
        gain = means.mean() / means
    else:  # whitepatch
        top = np.maximum(np.percentile(pix, 99, axis=0), 1e-3)
        gain = top.max() / top
    return np.clip(gain, GAIN_MIN, GAIN_MAX).astype(np.float32)


def apply_gains(img: np.ndarray, gains: np.ndarray) -> np.ndarray:
    """Multiply a BGR uint8 image by per-channel gains."""
    out = img.astype(np.float32) * gains.reshape(1, 1, 3)
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_white_balance(
    img: np.ndarray, mode: str = "none", reference: np.ndarray | None = None
) -> tuple[np.ndarray, str]:
    """White-balance ``img`` with gains measured on ``reference`` (default: ``img`` itself).

    Returns the corrected image and the mode actually applied (``"none"`` when the
    reference had too few near-neutral pixels). Unknown modes raise ValueError.
    """
    gains = estimate_gains(img if reference is None else reference, mode)
    if gains is None:
        return img, "none"
    return apply_gains(img, gains), mode
