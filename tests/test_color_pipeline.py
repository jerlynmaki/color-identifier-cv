"""Unit tests for colorid.color_pipeline.

Step C1 (midterm-equivalent refactor): the frozen midterm `color.py` is imported
read-only as the reference. On synthetic patches,
`analyze_roi(..., preset="midterm", white_balance="none", k=4, min_share=0.08)` must give
the same color names (and percentages, within rounding) as `color.analyze_zone`
followed by the midterm `ColorSmoother.get()` display filter.

Step C2 (v2 fixes): each fix is tested on a scene that reproduces its midterm failure,
and the v2 defaults must not break plain objects (no regressions).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from colorid import EMASmoother, analyze_roi, load_palette, nearest_color  # noqa: E402
from colorid.palette import FAMILIES, rgb_to_lab  # noqa: E402
from colorid.types import ColorResult  # noqa: E402

_spec = importlib.util.spec_from_file_location("midterm_color", ROOT / "color.py")
midterm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(midterm)

MIDTERM = {"preset": "midterm", "white_balance": "none", "k": 4, "min_share": 0.08}
MIDTERM_CSV = "colorid/palettes/midterm_colors.csv"


def solid(rgb: tuple[int, int, int], h: int = 120, w: int = 160) -> np.ndarray:
    """BGR image of one RGB color."""
    return np.full((h, w, 3), rgb[::-1], np.uint8)


def two_tone(rgb_a: tuple[int, int, int], rgb_b: tuple[int, int, int], frac: float = 0.5) -> np.ndarray:
    """Left part rgb_a, right part rgb_b (frac = share of rgb_a)."""
    img = solid(rgb_b)
    img[:, : int(img.shape[1] * frac)] = rgb_a[::-1]
    return img


def midterm_names(img: np.ndarray) -> list[tuple[str, int]]:
    """Midterm display output: analyze_zone(k=4) -> ColorSmoother -> get() (>= 8 %, rounded)."""
    res = midterm.analyze_zone(img, k=4)
    sm = midterm.ColorSmoother(0.25)
    sm.update(res["items"])
    return [(r["name"], r["pct"]) for r in sm.get()]


SOLIDS = {
    "Black": (15, 15, 15), "Gray": (128, 128, 128), "White": (250, 250, 250),
    "Red": (220, 25, 30), "Orange": (250, 135, 10), "Yellow": (255, 230, 10),
    "Brown": (125, 75, 35), "Beige": (235, 220, 190), "Pink": (255, 160, 190),
    "Green": (40, 160, 60), "Cyan": (10, 200, 225), "Blue": (35, 80, 225),
    "Purple": (130, 40, 160),
}

TWO_TONES = [
    ((220, 25, 30), (35, 80, 225), 0.5),  # red / blue
    ((255, 230, 10), (40, 160, 60), 0.7),  # yellow / green
    ((250, 250, 250), (15, 15, 15), 0.3),  # white / black
    ((250, 135, 10), (125, 75, 35), 0.6),  # orange / brown
    ((255, 160, 190), (130, 40, 160), 0.5),  # pink / purple
]


# ---------------------------------------------------------------- palette
def test_palette_matches_midterm() -> None:
    pal = load_palette(MIDTERM_CSV)
    assert len(pal) == 77
    assert set(pal.families) == set(FAMILIES) == {n for n, _ in midterm.PALETTE}
    assert [tuple(int(v) for v in c) for c in pal.rgb] == [c for _, c in midterm.PALETTE]
    assert list(pal.families) == [n for n, _ in midterm.PALETTE]
    assert np.allclose(pal.lab, midterm.PALETTE_LAB)


def test_nearest_color_matches_midterm() -> None:
    pal = load_palette(MIDTERM_CSV)
    rng = np.random.default_rng(0)
    for rgb in rng.integers(0, 256, size=(200, 3)):
        lab = rgb_to_lab(rgb)[0]
        _, fam = nearest_color(tuple(lab), pal)
        assert fam == midterm.nearest_color_name(lab)[0]


# ---------------------------------------------------------------- midterm equivalence
@pytest.mark.parametrize("family", list(SOLIDS))
def test_solid_patch_equals_midterm(family: str) -> None:
    img = solid(SOLIDS[family])
    res = analyze_roi(img, **MIDTERM)
    assert res.dominant.family == family
    assert res.dominant.percent == pytest.approx(100.0)
    assert res.secondary == []
    assert [s.family for s in res.shares] == [n for n, _ in midterm_names(img)]


@pytest.mark.parametrize("a,b,frac", TWO_TONES)
def test_two_tone_patch_equals_midterm(a: tuple, b: tuple, frac: float) -> None:
    img = two_tone(a, b, frac)
    res = analyze_roi(img, **MIDTERM)
    ref = midterm_names(img)
    assert [s.family for s in res.shares] == [n for n, _ in ref]
    for s, (_, pct) in zip(res.shares, ref, strict=True):
        assert abs(s.percent - pct) <= 1.0  # midterm rounds to whole percent
    assert sum(s.percent for s in res.shares) == pytest.approx(100.0)


def test_bbox_crop_equals_midterm_zone() -> None:
    frame = solid((40, 160, 60), 480, 640)
    frame[150:330, 220:420] = (225, 80, 35)  # blue object (BGR) in a green scene
    bbox = (220, 150, 420, 330)
    res = analyze_roi(frame, bbox, **MIDTERM)
    assert res.dominant.family == "Blue" and res.dominant.percent == pytest.approx(100.0)
    assert [s.family for s in res.shares] == [n for n, _ in midterm_names(frame[150:330, 220:420])]


def test_result_fields() -> None:
    res = analyze_roi(solid((250, 135, 10)), **MIDTERM)
    d = res.dominant
    assert isinstance(res, ColorResult)
    assert d.shade in load_palette(MIDTERM_CSV).names
    assert d.hex == "#{:02X}{:02X}{:02X}".format(*d.rgb)
    assert res.k_used == 4
    assert res.white_balance == "none"
    assert res.roi_pixels == 64 * 48


def test_deterministic() -> None:
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, size=(90, 120, 3), dtype=np.uint8)
    assert analyze_roi(img, **MIDTERM) == analyze_roi(img, **MIDTERM)


def test_grayworld_runs() -> None:
    res = analyze_roi(two_tone((220, 25, 30), (35, 80, 225)), preset="midterm", white_balance="grayworld", k=4)
    assert res.white_balance == "grayworld" and not res.is_unknown


# ---------------------------------------------------------------- bad ROIs never raise
@pytest.mark.parametrize(
    "frame,bbox",
    [
        (None, None),
        (np.zeros((0, 0, 3), np.uint8), None),
        (solid((200, 0, 0)), (50, 50, 50, 80)),  # zero width
        (solid((200, 0, 0)), (90, 90, 10, 10)),  # inverted
        (solid((200, 0, 0)), (1000, 1000, 1200, 1200)),  # outside the frame
        (solid((200, 0, 0)), (10, 10, 13, 13)),  # tiny: 3x3 = 9 px
        (np.zeros((2, 2, 3), np.uint8), None),  # tiny frame
        (np.zeros((10, 10, 5), np.uint8), None),  # bad channel count
    ],
)
def test_bad_roi_returns_unknown(frame: np.ndarray | None, bbox: tuple | None) -> None:
    res = analyze_roi(frame, bbox, **MIDTERM)
    assert res.is_unknown and res.dominant.family == "Unknown" and res.secondary == []


def test_partly_outside_bbox_is_clipped() -> None:
    res = analyze_roi(solid((220, 25, 30)), (-50, -50, 60, 60), **MIDTERM)
    assert res.dominant.family == "Red"


def test_grayscale_and_float_frames() -> None:
    gray = np.full((60, 80), 128, np.uint8)
    assert analyze_roi(gray, **MIDTERM).dominant.family == "Gray"
    flt = solid((220, 25, 30)).astype(np.float64)
    assert analyze_roi(flt, **MIDTERM).dominant.family == "Red"


def test_invalid_arguments_raise() -> None:
    with pytest.raises(ValueError):
        analyze_roi(solid((1, 2, 3)), white_balance="bogus")
    with pytest.raises(ValueError):
        analyze_roi(solid((1, 2, 3)), k="many")


# ---------------------------------------------------------------- smoothing
def test_smoother_matches_midterm() -> None:
    frames = [two_tone((220, 25, 30), (35, 80, 225), f) for f in (0.5, 0.8, 0.3, 0.6)]
    ref = midterm.ColorSmoother(0.25)
    sm = EMASmoother(0.25, min_share=0.08)
    for img in frames:
        ref.update(midterm.analyze_zone(img, k=4)["items"])
        out = sm.update(7, analyze_roi(img, **MIDTERM))
        exp = ref.get()
        assert [s.family for s in out.shares] == [r["name"] for r in exp]
        for s, r in zip(out.shares, exp, strict=True):
            assert abs(s.percent - r["pct"]) <= 1.0


def test_smoother_keys_are_independent_and_unknown_resets() -> None:
    sm = EMASmoother()
    red = analyze_roi(solid((220, 25, 30)), **MIDTERM)
    blue = analyze_roi(solid((35, 80, 225)), **MIDTERM)
    assert sm.update(1, red).dominant.family == "Red"
    assert sm.update(2, blue).dominant.family == "Blue"
    assert sm.update(1, red).dominant.family == "Red"
    unknown = analyze_roi(None)
    assert sm.update(1, unknown).is_unknown
    assert sm.update(1, blue).dominant.family == "Blue"  # history of key 1 was cleared


# ================================================================ Step C2: v2 fixes
def scene(obj_rgb: tuple[int, int, int], bg_rgb: tuple[int, int, int] = (150, 150, 148)) -> tuple:
    """640x480 BGR frame with one object box on a background, and that box."""
    frame = solid(bg_rgb, 480, 640)
    box = (200, 120, 440, 380)
    frame[120:380, 200:440] = obj_rgb[::-1]
    return frame, box


@pytest.mark.parametrize("family", list(SOLIDS))
def test_v2_solid_objects_on_background(family: str) -> None:
    frame, box = scene(SOLIDS[family])
    res = analyze_roi(frame, box)
    assert res.dominant.family == family
    assert res.dominant.shade in load_palette().names


def test_v2_palette_expanded_and_valid() -> None:
    pal, mid = load_palette(), load_palette(MIDTERM_CSV)
    assert len(pal) > len(mid) == 77
    assert set(pal.families) <= set(FAMILIES)
    assert all(pal.sources) and len(set(pal.names)) == len(pal)
    assert set(mid.names) <= set(pal.names)  # midterm shades kept


def test_v2_navy_is_blue_not_purple() -> None:
    """Failure 3 root cause: CSS Navy (0, 0, 128) is nearest a midterm Purple shade."""
    frame, box = scene((0, 0, 128))
    assert analyze_roi(frame, box, **MIDTERM).dominant.family == "Purple"
    assert analyze_roi(frame, box).dominant.family == "Blue"


def test_v2_dark_blue_keeps_hue() -> None:
    """Failure 2: a dark but chromatic blue is not reported as Black."""
    frame, box = scene((10, 12, 30), (80, 80, 78))
    assert analyze_roi(frame, box, **MIDTERM).dominant.family == "Black"
    assert analyze_roi(frame, box).dominant.family == "Blue"


def test_v2_true_black_stays_black() -> None:
    frame, box = scene((18, 18, 20))
    assert analyze_roi(frame, box).dominant.family == "Black"


def test_v2_white_balance_removes_warm_cast() -> None:
    """Failure 1: warm bulb + camera auto white balance on a close-up turns orange khaki/brown.

    The cast is measured on the gray wall outside the box and removed from the object.
    """
    frame = solid((175, 175, 170), 480, 640).astype(np.float32)
    box = (110, 60, 530, 440)  # the box fills most of the frame (close-up)
    frame[60:440, 110:530] = (25, 120, 240)  # orange (BGR)
    frame *= np.array([0.50, 0.78, 1.0], np.float32)  # warm bulb (BGR gains)
    means = frame.reshape(-1, 3).mean(axis=0)
    frame *= means.mean() / means  # camera gray-world AWB over the whole frame
    frame = np.clip(frame, 0, 255).astype(np.uint8)
    assert analyze_roi(frame, box, **MIDTERM).dominant.family != "Orange"
    res = analyze_roi(frame, box)
    assert res.white_balance == "grayworld" and res.dominant.family == "Orange"


def test_v2_white_balance_skipped_without_neutrals() -> None:
    res = analyze_roi(two_tone((220, 25, 30), (35, 80, 225)))
    assert res.white_balance == "none"
    assert {s.family for s in res.shares} == {"Red", "Blue"}


def test_v2_beige_object_not_neutralized() -> None:
    frame, box = scene((235, 220, 190))
    assert analyze_roi(frame, box).dominant.family == "Beige"


def test_v2_whitepatch_runs() -> None:
    frame, box = scene((220, 25, 30), (200, 200, 190))
    res = analyze_roi(frame, box, white_balance="whitepatch")
    assert res.white_balance == "whitepatch" and res.dominant.family == "Red"


def test_v2_minor_color_kept() -> None:
    """Failure 5: a ~6 % stripe is hidden by the midterm 8 % cutoff but reported by v2 (5 %)."""
    frame, box = scene((205, 30, 35))
    frame[245:262, 200:440] = (20, 215, 250)  # yellow stripe (BGR)
    assert "Yellow" not in [s.family for s in analyze_roi(frame, box, **MIDTERM).shares]
    assert "Yellow" in [s.family for s in analyze_roi(frame, box).shares]


def test_v2_white_label_is_not_glare() -> None:
    img = solid((15, 15, 15))
    img[:, :48] = 250
    assert [s.family for s in analyze_roi(img).shares] == ["Black", "White"]


def test_v2_specular_highlight_masked() -> None:
    frame, box = scene((200, 30, 40))
    frame[150:350, 300:316] = 255  # thin clipped highlight
    assert [s.family for s in analyze_roi(frame, box).shares] == ["Red"]


def test_v2_background_bleed_suppressed() -> None:
    """Failure 4 mechanism: background color showing inside the box is dropped."""
    frame, box = scene((220, 25, 30), (40, 160, 60))
    frame[150:350, 300:390] = (60, 160, 40)  # background green visible through the object (BGR)
    res = analyze_roi(frame, box)
    assert res.dominant.family == "Red" and res.dominant.percent > 85
    assert "Green" not in [s.family for s in res.shares]  # only blurred red/green edge pixels remain
    assert "Green" in [s.family for s in analyze_roi(frame, box, **MIDTERM).shares]


def test_v2_adaptive_k() -> None:
    assert analyze_roi(solid((35, 80, 225))).k_used == 1
    res = analyze_roi(two_tone((220, 25, 30), (40, 160, 60)))
    assert 2 <= res.k_used <= 5 and {s.family for s in res.shares} == {"Red", "Green"}


def test_v2_shading_merge() -> None:
    """Failure 3: shaded folds of one blue object are not split into Blue + Purple."""
    frame, box = scene((20, 28, 120))
    x = np.linspace(0, 5 * np.pi, 240)
    shade = (0.55 + 0.45 * np.sin(x))[None, :, None]
    obj = np.array([120, 10, 12], np.float32) * shade + (1 - shade) * np.array([10, 0, 14], np.float32)
    frame[120:380, 200:440] = obj.astype(np.uint8)
    assert [s.family for s in analyze_roi(frame, box).shares] == ["Blue"]


def test_v2_invalid_preset_raises() -> None:
    with pytest.raises(ValueError):
        analyze_roi(solid((1, 2, 3)), preset="v3")


def test_regression_script_no_regressions(tmp_path: Path) -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    import color_regression as cr

    rows = cr.run(cr.synthetic_cases(), tmp_path)
    assert list(rows[0]) == cr.FIELDS
    assert (tmp_path / "regression.csv").exists() and (tmp_path / "before_after.png").exists()
    assert not [r["case"] for r in rows if r["fixed"] == "regressed"]
    assert all(r["fixed"] in {"yes", "no", "kept"} for r in rows)
