"""White balance for the color pipeline.

Step C1 ports the midterm's gray-world white balance (`color.gray_world`, toggled
with the `w` key) unchanged. Step C2 adds white-patch and tunes the defaults.
"""

from __future__ import annotations

import numpy as np

MODES = ("none", "grayworld")


def gray_world(img: np.ndarray) -> np.ndarray:
    """Gray-world white balance: scale channels so their means are equal (midterm port)."""
    sample = img[::8, ::8].reshape(-1, 3).astype(np.float32)
    means = np.maximum(sample.mean(axis=0), 1e-3)
    gain = means.mean() / means
    out = img.astype(np.float32) * gain.reshape(1, 1, 3)
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_white_balance(img: np.ndarray, mode: str = "none") -> np.ndarray:
    """Apply a white-balance mode to a BGR uint8 image. Unknown modes raise ValueError."""
    if mode == "none":
        return img
    if mode == "grayworld":
        return gray_world(img)
    raise ValueError(f"white_balance must be one of {MODES}, got {mode!r}")
