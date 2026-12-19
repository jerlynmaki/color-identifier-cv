"""Midterm vs v2 color regression benchmark -> results/color/ (Step C2).

For every case the same image and box go through

* **midterm**: the frozen ``color.py`` (``analyze_zone(k=4)`` then the
  ``ColorSmoother.get()`` display filter, which hides colors below 8 %), and
* **v2**: ``colorid.analyze_roi`` with its defaults (all Step C2 fixes),

and the result is written to ``results/color/regression.csv`` (schema: ai/CLAUDE.md §4.5)
plus a side-by-side figure ``results/color/before_after.png``.

Case sources:

1. **Real photos** (re-shoots of the midterm failure objects): images in ``--cases``
   listed in ``--cases/cases.csv`` with the columns
   ``file,case,expected_family,target,x1,y1,x2,y2``. ``target`` is ``dominant`` (score
   the top color) or ``secondary`` (score whether ``expected_family`` is reported at
   all, for failure 5). An empty box means the whole image. Case names are prefixed
   ``real_``.
2. **Synthetic simulations** (``--synthetic``, on by default): rendered scenes that
   mimic each midterm failure mode (warm light + camera auto white balance, dim dark
   blue, shaded navy folds, clear glass over a colored backdrop, a thin minor stripe),
   plus control scenes that the midterm already got right, to catch regressions. Case
   names are prefixed ``synthetic_``. The images are saved to ``results/color/synthetic/``.
   The failure scenes were set up so the frozen midterm reproduces the documented
   failure. They stand in for the real objects and do not replace them.

Usage::

    python scripts/color_regression.py --cases test_media/unseen/regression --out results/color
    python scripts/color_regression.py --no-synthetic --cases test_media/unseen/regression
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from colorid import analyze_roi  # noqa: E402
from colorid.types import BBox, ColorResult  # noqa: E402

FIELDS = ["case", "expected_family", "midterm_family", "midterm_pct", "v2_family", "v2_pct", "fixed"]


@dataclass(frozen=True)
class Reported:
    """A midterm result as printed in the midterm report, for the original object."""

    figure: str
    obj: str
    shares: tuple[tuple[str, float], ...]  # (color name as printed, percent)
    failure: bool  # True if the midterm got this object wrong


# The documented "before" values. Source: midterm report (docs/report, midterm
# documentation), Figs. 2-5. The original objects are no longer available, so the real
# cases are stand-ins photographed for v2 (test_media/unseen/regression/cases.csv). The
# midterm_* columns of regression.csv are measured live on the stand-in photo with the
# frozen color.py. These figures are printed next to them and are never mixed into the CSV.
MIDTERM_REPORTED: dict[str, Reported] = {
    "real_fig2_navy_logo_jacket": Reported("Fig. 2", "navy logo pouch",
                                           (("Pink", 47.0), ("Purple", 37.0), ("Blue", 16.0)), True),
    "real_fig3_transparent_bottle": Reported("Fig. 3", "transparent blue bottle",
                                             (("Cyan", 71.0), ("Blue", 29.0)), True),
    "real_fig4_black_mouse": Reported("Fig. 4", "black A4Tech mouse", (("Black", 100.0),), False),
    "real_fig5_orange_vase": Reported("Fig. 5", "orange vitamin box", (("Khaki", 36.5),), True),
}


def reported_text(r: Reported) -> str:
    """'Fig. 2 navy logo pouch: Pink 47% / Purple 37% / Blue 16%'."""
    return f"{r.figure} {r.obj}: " + " / ".join(f"{n} {p:g}%" for n, p in r.shares)


def is_failure_case(name: str) -> bool:
    """Synthetic F1-F5 sims, and real cases the midterm report shows as wrong."""
    if name in MIDTERM_REPORTED:
        return MIDTERM_REPORTED[name].failure
    return name.startswith("real_") or name.split("_")[1].startswith("F")


@dataclass
class Case:
    """One regression case: an image, the box to analyse and the expected family."""

    name: str
    image: np.ndarray  # BGR uint8
    bbox: BBox | None
    expected: str
    target: str = "dominant"  # "dominant" | "secondary"
    failure: str = ""  # midterm failure number it simulates ("1".."5"), "" for controls


def load_midterm() -> ModuleType:
    """Import the frozen midterm color.py read-only."""
    spec = importlib.util.spec_from_file_location("midterm_color", ROOT / "color.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def midterm_shares(mod: ModuleType, img: np.ndarray, bbox: BBox | None) -> list[tuple[str, float]]:
    """Midterm display output for the zone ``bbox``: [(family, pct)] sorted by pct."""
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        img = img[y1:y2, x1:x2]
    res = mod.analyze_zone(img, k=4)
    sm = mod.ColorSmoother(0.25)
    sm.update(res["items"])
    return [(r["name"], float(r["pct"])) for r in sm.get()]


def v2_shares(res: ColorResult) -> list[tuple[str, float]]:
    return [(s.family, s.percent) for s in res.shares if not res.is_unknown]


def score(shares: list[tuple[str, float]], expected: str, target: str) -> tuple[str, float, bool]:
    """(reported family, its pct, correct?) for one pipeline's output."""
    if not shares:
        return "Unknown", 0.0, False
    if target == "secondary":
        pct = next((p for f, p in shares if f == expected), 0.0)
        return (expected if pct > 0 else "-"), pct, pct > 0
    fam, pct = shares[0]
    return fam, pct, fam == expected


def verdict(mid_ok: bool, v2_ok: bool) -> str:
    """yes = midterm wrong, v2 right; no = both wrong; kept = both right; regressed = v2 broke it."""
    return {(False, True): "yes", (False, False): "no", (True, True): "kept", (True, False): "regressed"}[
        (mid_ok, v2_ok)
    ]


# ---------------------------------------------------------------- synthetic scenes
H, W = 480, 640


class Scene:
    """Tiny renderer: flat-colored regions in linear-ish RGB, then light and camera effects."""

    def __init__(self, bg_rgb: tuple[int, int, int], seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        self.img = np.empty((H, W, 3), np.float32)
        self.img[:] = bg_rgb
        # mild texture/vignetting so the background is not perfectly flat
        yy, xx = np.mgrid[0:H, 0:W]
        vig = 1.0 - 0.12 * (((xx - W / 2) / W) ** 2 + ((yy - H / 2) / H) ** 2) * 4
        self.img *= vig[..., None]

    def rect(self, box: BBox, rgb: tuple[int, int, int] | np.ndarray) -> Scene:
        x1, y1, x2, y2 = box
        self.img[y1:y2, x1:x2] = rgb
        return self

    def light(self, gains: tuple[float, float, float]) -> Scene:
        """Colored illuminant (RGB channel gains)."""
        self.img *= np.array(gains, np.float32)
        return self

    def camera_awb(self, strength: float) -> Scene:
        """Camera auto white balance: full-frame gray-world, partially applied."""
        means = np.maximum(self.img.reshape(-1, 3).mean(axis=0), 1e-3)
        gain = (means.mean() / means) ** strength
        self.img *= gain
        return self

    def render(self, exposure: float = 1.0, noise: float = 3.0) -> np.ndarray:
        out = self.img * exposure + self.rng.normal(0, noise, self.img.shape)
        return np.clip(out, 0, 255).astype(np.uint8)[..., ::-1].copy()  # RGB -> BGR


def synthetic_cases() -> list[Case]:
    """Deterministic synthetic stand-ins for the 5 midterm failures, plus controls."""
    cases: list[Case] = []
    box = (200, 120, 440, 400)  # object box (xyxy)

    # F1: orange vitamin box, warm indoor bulb; the camera's auto white balance neutralizes
    # the close-up (the box fills most of the frame), so orange turns into a dull khaki.
    big = (110, 60, 530, 440)
    s = Scene((175, 175, 170), 1).rect(big, (240, 120, 25)).light((1.0, 0.78, 0.50)).camera_awb(1.0)
    cases.append(Case("synthetic_F1_orange_box_warm_light", s.render(1.05), big, "Orange", failure="1"))

    # F2: dark blue object in a dim room (low L*), webcam noise.
    s = Scene((140, 140, 135), 2).rect(box, (22, 30, 62))
    cases.append(Case("synthetic_F2_dark_blue_dim", s.render(0.55, 3.0), box, "Blue", failure="2"))

    # F3: navy shirt logo with shaded folds (shadows darken and shift slightly toward red).
    s = Scene((205, 205, 200), 3)
    x1, y1, x2, y2 = box
    t = np.linspace(0, 5 * np.pi, x2 - x1)
    shade = (0.55 + 0.45 * np.sin(t))[None, :, None]
    navy = np.array([12, 10, 128], np.float32)  # webcams over-saturate navy toward violet
    s.img[y1:y2, x1:x2] = navy * shade + (1 - shade) * np.array([14, 0, 10], np.float32)
    cases.append(Case("synthetic_F3_navy_logo_folds", s.render(1.0), box, "Blue", failure="3"))

    # F4: clear glass bottle in front of a cyan-to-blue backdrop (the background shows through).
    s = Scene((0, 0, 0), 4)
    grad = np.linspace(0, 1, W)[None, :, None]
    s.img[:] = (1 - grad) * np.array([20, 185, 205]) + grad * np.array([40, 95, 200])
    bx = (260, 90, 380, 420)
    bx1, by1, bx2, by2 = bx
    s.img[by1:by2, bx1:bx2] = s.img[by1:by2, bx1:bx2] * 0.72 + np.array([200, 205, 205]) * 0.28
    s.img[by1 + 20 : by2 - 20, bx1 + 30 : bx1 + 42] = (252, 252, 252)  # specular streak
    cases.append(Case("synthetic_F4_glass_bottle", s.render(1.0), bx, "White", failure="4"))

    # F5: red object with a thin yellow stripe (~6 % of the box): hidden by the 8 % cutoff.
    s = Scene((185, 185, 180), 5).rect(box, (205, 30, 35)).rect((200, 250, 440, 268), (250, 215, 20))
    cases.append(Case("synthetic_F5_minor_yellow_stripe", s.render(1.0), box, "Yellow", "secondary", "5"))

    # Controls (midterm already right): catch regressions from the fixes.
    controls = [
        ("red_mug_daylight", (190, 190, 185), (200, 30, 40), (1.0, 1.0, 1.0), 1.0, "Red"),
        ("green_book_desk", (225, 225, 220), (35, 140, 60), (1.0, 1.0, 1.0), 1.0, "Green"),
        ("yellow_cup_warm", (170, 170, 165), (245, 215, 30), (1.0, 0.92, 0.75), 1.0, "Yellow"),
        ("black_phone_beige_table", (215, 195, 165), (22, 22, 24), (1.0, 1.0, 1.0), 1.0, "Black"),
        ("white_paper_gray_table", (120, 120, 118), (240, 240, 238), (1.0, 1.0, 1.0), 1.0, "White"),
        ("purple_bag_daylight", (200, 200, 195), (120, 40, 150), (1.0, 1.0, 1.0), 1.0, "Purple"),
        ("brown_wallet_white_desk", (230, 230, 228), (115, 70, 35), (1.0, 1.0, 1.0), 1.0, "Brown"),
        ("pink_bottle_daylight", (180, 180, 178), (250, 150, 185), (1.0, 1.0, 1.0), 1.0, "Pink"),
    ]
    for i, (name, bg, obj, gains, exp, fam) in enumerate(controls):
        s = Scene(bg, 100 + i).rect(box, obj).light(gains)
        cases.append(Case(f"synthetic_control_{name}", s.render(exp), box, fam))
    return cases


# ---------------------------------------------------------------- real photos
def real_cases(folder: Path) -> list[Case]:
    """Cases listed in ``folder/cases.csv`` (missing file -> no real cases)."""
    manifest = folder / "cases.csv"
    if not manifest.exists():
        return []
    cases = []
    with open(manifest, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            img = cv2.imread(str(folder / row["file"]))
            if img is None:
                print(f"[WARN] cannot read {folder / row['file']}, skipped", file=sys.stderr)
                continue
            coords = [row.get(c, "").strip() for c in ("x1", "y1", "x2", "y2")]
            bbox = tuple(int(float(c)) for c in coords) if all(coords) else None
            name = row.get("case", "").strip() or Path(row["file"]).stem
            cases.append(
                Case(f"real_{name}", img, bbox, row["expected_family"].strip(),
                     (row.get("target") or "dominant").strip())
            )
    return cases


# ---------------------------------------------------------------- figure
def _bar(ax, shares: list[tuple[str, float]], swatches: dict[str, str], title: str) -> None:
    left = 0.0
    for fam, pct in shares:
        ax.barh(0, pct, left=left, color=swatches.get(fam, "#888888"), edgecolor="white")
        dark = fam in ("Black", "Blue", "Purple", "Brown", "Red", "Green")
        if pct >= 4:
            text = f"{fam}\n{pct:.0f}%" if pct >= 9 else f"{pct:.0f}%"
            ax.text(left + pct / 2, 0, text, ha="center", va="center", fontsize=7,
                    color="white" if dark else "black")
        left += pct
    ax.set_xlim(0, 100)
    ax.set_yticks([])
    ax.set_xticks([0, 50, 100])
    ax.tick_params(labelsize=7)
    ax.set_title(title, fontsize=8)


FAMILY_SWATCH = {
    "Black": "#1a1a1a", "Gray": "#808080", "White": "#f2f2f2", "Red": "#d62728", "Orange": "#ff8c00",
    "Yellow": "#ffd700", "Brown": "#7b4a1e", "Beige": "#e6d2b0", "Pink": "#ff99bb", "Green": "#2e9e44",
    "Cyan": "#18c0d0", "Blue": "#2457d6", "Purple": "#7f2aa0", "Unknown": "#cccccc",
}


def save_figure(rows: list[dict], cases: list[Case], details: list[tuple], out: Path) -> None:
    """Grid: one row per case (image with box | midterm bar | v2 bar)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(cases)
    fig, axes = plt.subplots(n, 3, figsize=(11, 1.55 * n + 0.8), gridspec_kw={"width_ratios": [1, 2, 2]})
    axes = np.atleast_2d(axes)
    for i, (case, row, (mid, v2)) in enumerate(zip(cases, rows, details, strict=True)):
        img = case.image.copy()
        if case.bbox is not None:
            x1, y1, x2, y2 = case.bbox
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), max(2, img.shape[1] // 200))
        axes[i, 0].imshow(img[..., ::-1])
        axes[i, 0].axis("off")
        label = case.name.replace("synthetic_", "syn ").replace("real_", "real ")
        rep = MIDTERM_REPORTED.get(case.name)
        axes[i, 0].set_title(label + (f"\nreport {reported_text(rep)}" if rep else ""), fontsize=6)
        tgt = f"expected {case.expected}" + (" (secondary)" if case.target == "secondary" else "")
        _bar(axes[i, 1], mid, FAMILY_SWATCH, f"midterm: {row['midterm_family']}  [{tgt}]")
        _bar(axes[i, 2], v2, FAMILY_SWATCH, f"v2: {row['v2_family']}  -> fixed = {row['fixed']}")
    fig.suptitle("Color regression: midterm color.py vs v2 colorid (share of ROI pixels, %)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(out, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- main
def run(cases: list[Case], out: Path) -> list[dict]:
    """Score every case, write regression.csv and before_after.png, return the rows."""
    mod = load_midterm()
    out.mkdir(parents=True, exist_ok=True)
    rows, details = [], []
    for c in cases:
        mid = midterm_shares(mod, c.image, c.bbox)
        v2 = v2_shares(analyze_roi(c.image, c.bbox))
        m_fam, m_pct, m_ok = score(mid, c.expected, c.target)
        v_fam, v_pct, v_ok = score(v2, c.expected, c.target)
        rows.append({
            "case": c.name, "expected_family": c.expected,
            "midterm_family": m_fam, "midterm_pct": f"{m_pct:.1f}",
            "v2_family": v_fam, "v2_pct": f"{v_pct:.1f}", "fixed": verdict(m_ok, v_ok),
        })
        details.append((mid, v2))
    with open(out / "regression.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    if cases:
        save_figure(rows, cases, details, out / "before_after.png")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", type=Path, default=Path("test_media/unseen/regression"),
                    help="folder with real re-shoot photos and cases.csv (default: %(default)s)")
    ap.add_argument("--out", type=Path, default=Path("results/color"), help="output folder (default: %(default)s)")
    ap.add_argument("--synthetic", action=argparse.BooleanOptionalAction, default=True,
                    help="include the synthetic failure simulations and controls (default: on)")
    args = ap.parse_args()

    cases = real_cases(args.cases)
    if not cases:
        print(f"[INFO] no real cases in {args.cases / 'cases.csv'} (re-shoots not added yet)")
    if args.synthetic:
        syn = synthetic_cases()
        (args.out / "synthetic").mkdir(parents=True, exist_ok=True)
        for c in syn:
            cv2.imwrite(str(args.out / "synthetic" / f"{c.name}.jpg"), c.image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        cases += syn
    if not cases:
        sys.exit("no cases: add photos + cases.csv to --cases or enable --synthetic")

    rows = run(cases, args.out)
    width = max(len(r["case"]) for r in rows)
    print(f"{'case':{width}}  expected  midterm         v2              fixed")
    for r in rows:
        print(f"{r['case']:{width}}  {r['expected_family']:8}  {r['midterm_family']:7} {float(r['midterm_pct']):5.1f}%"
              f"   {r['v2_family']:7} {float(r['v2_pct']):5.1f}%   {r['fixed']}")
    shown = [r for r in rows if r["case"] in MIDTERM_REPORTED]
    if shown:
        print("\nmidterm report (original objects; the rows above are measured on the stand-ins):")
        for r in shown:
            print(f"  {r['case']:{width}}  {reported_text(MIDTERM_REPORTED[r['case']])}")
    fails = [r for r in rows if is_failure_case(r["case"])]
    n_fixed = sum(r["fixed"] == "yes" for r in fails)
    n_regr = sum(r["fixed"] == "regressed" for r in rows)
    print(f"\nfailure cases fixed: {n_fixed}/{len(fails)}   regressions (any case): {n_regr}/{len(rows)}")
    print(f"wrote {args.out / 'regression.csv'} and {args.out / 'before_after.png'}")


if __name__ == "__main__":
    main()
