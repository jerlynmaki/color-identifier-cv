"""YOLOv8 detection + per-box color identification (rubric "inference code").

Each frame goes through three stages:

1. **Detect.** A YOLOv8 model (``weights/best.pt``, from Dev B's Step B2) finds the objects.
   Its boxes replace the midterm's fixed Sampling Zone and background subtraction.
2. **Name colors.** `colorid.analyze_roi` runs on every box: white balance, glare and
   background-bleed masking, adaptive K-Means in LAB, and palette naming. It returns the
   dominant and secondary color families with their shares, RGB and HEX.
3. **Show and log.** The overlay follows the Figma camera-first UI (ai/CLAUDE.md §1.2):
   yellow boxes, labels such as ``box 0.91 · Orange 62%`` with a color dot, a
   ``Live · 24 FPS · 2 objects`` status pill and a toolbar (Freeze, Calibrate white,
   Switch camera, Mirror, Save). With ``--show`` a "Selected object" side panel lists the
   top-3 colors of the most confident box (or the box you click). Each detection is
   written to ``predictions.csv`` (§4.5) when ``--csv`` is given.

Sources: an image, a folder (its images and videos), a video file, or a webcam index.
With ``--track`` each tracked object gets its own `EMASmoother` (alpha = 0.25), so its
color names stay steady from frame to frame.

Examples::

    python inference.py --weights yolov8s.pt --source test_media/unseen/images --save-dir results/unseen/_dev --csv
    python inference.py --weights weights/best.pt --source 0 --show --track
    python inference.py --weights weights/best.pt --source test_media/unseen/videos --csv --track

Live keys (``--show``): F freeze, C calibrate white, S switch camera, M mirror,
P save snapshot, Q or Esc quit. The toolbar buttons and the boxes can also be clicked.

Contract: ai/CLAUDE.md §4.3 (``load_model``, ``detect``, ``annotate``), §4.4 (CLI),
§4.5 (``predictions.csv``).
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from colorid import EMASmoother, analyze_roi
from colorid.types import ColorResult, Detection
from colorid.white_balance import apply_gains, estimate_gains

if TYPE_CHECKING:  # ultralytics is imported lazily so `--help` and unit tests stay fast
    from ultralytics import YOLO

DEFAULT_WEIGHTS = "weights/best.pt"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
PRETRAINED_PREFIX = "yolov8"  # bare yolov8{n,s,m,l,x}.pt names are downloaded by ultralytics

CSV_COLUMNS = [
    "file", "frame", "det_id", "track_id", "class_name", "conf", "x1", "y1", "x2", "y2",
    "dominant_family", "dominant_shade", "dominant_pct", "dominant_hex", "secondary", "wb",
]

# --- Figma design tokens (file "Color Identifier v2 – Camera-First UI", frame "A1 · Daylight") ---
YELLOW = (250, 204, 21)  # #FACC15: detection boxes and label chips
INK = (23, 23, 23)  # label and panel text
MUTED = (107, 104, 98)  # secondary text
PILL = (40, 37, 33)  # #282521: "Live" status pill
LIVE_DOT = (34, 197, 94)  # #22C55E
PAUSED_DOT = (234, 88, 12)  # status dot while frozen
WHITE = (255, 255, 255)
BORDER = (226, 223, 215)  # toolbar button and panel outlines
TRACK_BG = (241, 239, 233)  # empty part of the share bar
ACTIVE = (29, 78, 216)  # #1D4ED8: an active toolbar toggle (Freeze, Mirror, Calibrate)
TOOLBAR = ("Freeze", "Calibrate white", "Switch camera", "Mirror", "Save")
TOOL_KEYS = {"Freeze": "f", "Calibrate white": "c", "Switch camera": "s", "Mirror": "m", "Save": "p"}
PANEL_W = 380  # Figma "Object Panel" width at 1440x900

_FONT_FILES = {
    False: ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf", "Helvetica.ttc"),
    True: ("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf", "Helvetica.ttc"),
}
_font_cache: dict[tuple[int, bool], ImageFont.ImageFont | ImageFont.FreeTypeFont] = {}


# ----------------------------------------------------------------------------- model + detection
def load_model(weights: str = DEFAULT_WEIGHTS) -> YOLO:
    """Load a YOLOv8 detector.

    Args:
        weights: path to a ``.pt`` file (normally ``weights/best.pt``), or a bare pretrained
            name such as ``yolov8s.pt`` that ultralytics downloads (development fallback only).

    Raises:
        FileNotFoundError: the weights file does not exist (with a hint on where it comes from).
        ValueError: the weights are not a YOLOv8 model.
    """
    p = Path(weights)
    bare_pretrained = p.parent == Path(".") and p.name.startswith(PRETRAINED_PREFIX) and p.suffix == ".pt"
    if not p.exists() and not bare_pretrained:
        hint = (
            " weights/best.pt is produced by Dev B's Step B2 (full training run)."
            " Until it exists, develop with --weights yolov8s.pt (COCO-pretrained, never for final results)."
            if p.as_posix().endswith("weights/best.pt")
            else ""
        )
        raise FileNotFoundError(f"weights file not found: {weights}.{hint}")
    if p.name.startswith("yolo11") or p.name.startswith("yolov5"):
        raise ValueError(f"only YOLOv8 weights are allowed in this project, got {p.name}")
    from ultralytics import YOLO  # noqa: PLC0415 - heavy import, done on demand

    return YOLO(str(weights))


def detect(model: YOLO, frame: np.ndarray, conf: float = 0.25, iou: float = 0.5, track: bool = False,
           *, imgsz: int = 640, device: str | None = None) -> list[Detection]:
    """Run the detector on one BGR frame and return the boxes (no color yet).

    Args:
        model: a loaded YOLOv8 model (`load_model`).
        frame: BGR uint8 image.
        conf: minimum confidence, 0-1.
        iou: NMS IoU threshold.
        track: use ByteTrack (``persist=True``) so each object keeps a ``track_id`` across frames.
        imgsz: inference size in pixels.
        device: ``"cpu"``, ``"0"`` (first GPU) or None for automatic.
    """
    kw: dict[str, Any] = {"conf": conf, "iou": iou, "imgsz": imgsz, "verbose": False}
    if device:
        kw["device"] = device
    if track:
        res = model.track(frame, persist=True, tracker="bytetrack.yaml", **kw)[0]
    else:
        res = model.predict(frame, **kw)[0]
    names = res.names
    boxes = res.boxes
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = boxes.xyxy.cpu().numpy()
    confs = boxes.conf.cpu().numpy()
    clss = boxes.cls.cpu().numpy().astype(int)
    ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [None] * len(xyxy)
    h, w = frame.shape[:2]
    dets = []
    for (x1, y1, x2, y2), c, k, tid in zip(xyxy, confs, clss, ids, strict=True):
        bbox = (max(0, int(round(x1))), max(0, int(round(y1))), min(w, int(round(x2))), min(h, int(round(y2))))
        dets.append(Detection(class_id=int(k), class_name=str(names[int(k)]), conf=float(c), bbox=bbox,
                              track_id=None if tid is None else int(tid)))
    dets.sort(key=lambda d: d.conf, reverse=True)
    return dets


def reset_tracker(model: YOLO) -> None:
    """Forget ByteTrack state, so ids from one video do not leak into the next."""
    predictor = getattr(model, "predictor", None)
    for t in getattr(predictor, "trackers", None) or []:
        if hasattr(t, "reset"):
            t.reset()


def add_colors(frame: np.ndarray, dets: list[Detection], *, white_balance: str = "grayworld",
               gains: np.ndarray | None = None, smoother: EMASmoother | None = None) -> list[Detection]:
    """Fill ``det.color`` for every detection by running `analyze_roi` on its box.

    Args:
        frame: the original (un-augmented, un-mirrored-for-display) BGR frame.
        dets: detections from `detect`; changed in place and returned.
        white_balance: mode passed to `analyze_roi` ("none", "grayworld", "whitepatch").
        gains: fixed BGR gains from "Calibrate white"; when given they are applied to the frame
            and the per-box white balance is turned off (the result reports "whitepatch").
        smoother: per-track EMA; used only for detections that have a ``track_id``.
    """
    src, wb = frame, white_balance
    if gains is not None:
        src, wb = apply_gains(frame, gains), "none"
    for d in dets:
        res = analyze_roi(src, d.bbox, white_balance=wb)
        if gains is not None and not res.is_unknown:
            res.white_balance = "whitepatch"
        if smoother is not None and d.track_id is not None:
            res = smoother.update(d.track_id, res)
        d.color = res
    return dets


# ----------------------------------------------------------------------------- text + labels
def format_label(det: Detection) -> str:
    """Box label from the Figma: ``"<class> <conf> · <Family> <pct>%"``, e.g. ``"box 0.91 · Orange 62%"``."""
    head = f"{det.class_name} {det.conf:.2f}"
    c = det.color
    if c is None or c.is_unknown:
        return f"{head} · Unknown"
    return f"{head} · {c.dominant.family} {c.dominant.percent:.0f}%"


def format_secondary(color: ColorResult | None) -> str:
    """``predictions.csv`` ``secondary`` column: ``"Family:pct;Family:pct"``."""
    if color is None:
        return ""
    return ";".join(f"{s.family}:{s.percent:.1f}" for s in color.secondary)


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """A sans-serif font (Figma uses Inter); falls back to Pillow's bundled font."""
    key = (size, bold)
    if key not in _font_cache:
        font = None
        for name in _FONT_FILES[bold]:
            try:
                font = ImageFont.truetype(name, size)
                break
            except OSError:
                continue
        if font is None:
            try:
                font = ImageFont.load_default(size=size)
            except TypeError:  # Pillow < 10.1
                font = ImageFont.load_default()
        _font_cache[key] = font
    return _font_cache[key]


def _text_w(draw: ImageDraw.ImageDraw, text: str, font: Any) -> int:
    left, _, right, _ = draw.textbbox((0, 0), text, font=font)
    return int(right - left)


def _ui_scale(h: int) -> float:
    """UI scale: 1.0 for a 720-px-high frame, never below 0.7."""
    return max(0.7, h / 720.0)


# ----------------------------------------------------------------------------- drawing
def annotate(frame: np.ndarray, detections: list[Detection], *, status: str | None = None,
             paused: bool = False, toolbar: bool = False, active: set[str] | None = None,
             selected: int | None = None) -> np.ndarray:
    """Draw the Figma camera overlay on a copy of ``frame`` (same size, BGR).

    Args:
        frame: BGR uint8 image.
        detections: detections with (optional) colors.
        status: text for the top-left pill, e.g. ``"Live · 24 FPS · 2 objects"``; None hides it.
        paused: show the status dot in orange (frozen view).
        toolbar: draw the bottom toolbar (Freeze, Calibrate white, Switch camera, Mirror, Save).
        active: toolbar buttons drawn as switched on.
        selected: index of the selected detection (drawn with a thicker box).

    Returns:
        The annotated BGR image. Labels read ``"<class> <conf> · <Family> <pct>%"`` on a yellow chip
        with a dot of the dominant color, above yellow rounded boxes.
    """
    h, w = frame.shape[:2]
    s = _ui_scale(h)
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)
    font = _font(round(14 * s), bold=True)
    pad_x, gap = round(8 * s), round(6 * s)
    line = max(2, round(3 * s))

    for i, d in enumerate(detections):  # boxes first, so no box line crosses a label
        width = line + (2 if i == selected else 0)
        draw.rounded_rectangle(d.bbox, radius=round(6 * s), outline=YELLOW, width=width)
    placed: list[tuple[int, int, int, int]] = []
    dot, ch, step = round(10 * s), round(24 * s), round(26 * s)
    for d in detections:  # most confident first: it gets the spot right above its box
        x1, y1 = d.bbox[0], d.bbox[1]
        text = format_label(d)
        cw = pad_x * 2 + dot + gap + _text_w(draw, text, font)
        cx = min(max(0, x1), max(0, w - cw))
        cy = _free_slot(cx, cw, ch, y1 - ch - round(6 * s), y1 + round(4 * s), step, h, placed)
        placed.append((cx, cy, cx + cw, cy + ch))
        draw.rounded_rectangle((cx, cy, cx + cw, cy + ch), radius=round(4 * s), fill=YELLOW)
        dot_rgb = d.color.dominant.rgb if d.color is not None and not d.color.is_unknown else (160, 160, 160)
        dy = cy + (ch - dot) // 2
        draw.ellipse((cx + pad_x, dy, cx + pad_x + dot, dy + dot), fill=tuple(dot_rgb), outline=INK, width=1)
        draw.text((cx + pad_x + dot + gap, cy + ch // 2), text, font=font, fill=INK, anchor="lm")

    if status:
        _draw_status(draw, status, s, paused)
    if toolbar:
        lay = toolbar_layout(w, h, draw)
        rects = list(lay.values())
        p8 = round(8 * s)
        draw.rounded_rectangle((rects[0][0] - p8, rects[0][1] - p8, rects[-1][2] + p8, rects[-1][3] + p8),
                               radius=(rects[0][3] - rects[0][1]) // 2 + p8, fill=WHITE)  # Figma toolbar pill
        for name, (bx1, by1, bx2, by2) in lay.items():
            on = name in (active or set())
            draw.rounded_rectangle((bx1, by1, bx2, by2), radius=(by2 - by1) // 2,
                                   fill=ACTIVE if on else WHITE, outline=ACTIVE if on else BORDER, width=1)
            draw.text(((bx1 + bx2) // 2, (by1 + by2) // 2), name, font=_font(round(14 * s)),
                      fill=WHITE if on else INK, anchor="mm")
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def _free_slot(cx: int, cw: int, ch: int, above: int, inside: int, step: int, h: int,
               placed: list[tuple[int, int, int, int]]) -> int:
    """Top y for a label chip: above its box if free, else stacked higher, else inside going down."""

    def free(y: int) -> bool:
        return all(cx + cw <= a or cx >= c or y + ch <= b or y >= e for a, b, c, e in placed)

    y = above
    while y >= 0:
        if free(y):
            return y
        y -= step
    y = max(0, inside)
    while y + ch <= h:
        if free(y):
            return y
        y += step
    return max(0, min(above, h - ch))  # crowded frame: overlap is unavoidable


def _draw_status(draw: ImageDraw.ImageDraw, text: str, s: float, paused: bool) -> None:
    font = _font(round(13 * s))
    x, y = round(20 * s), round(20 * s)
    ph, dot = round(30 * s), round(8 * s)
    pw = round(12 * s) + dot + round(8 * s) + _text_w(draw, text, font) + round(12 * s)
    draw.rounded_rectangle((x, y, x + pw, y + ph), radius=ph // 2, fill=PILL)
    dx, dy = x + round(12 * s), y + (ph - dot) // 2
    draw.ellipse((dx, dy, dx + dot, dy + dot), fill=PAUSED_DOT if paused else LIVE_DOT)
    draw.text((dx + dot + round(8 * s), y + ph // 2), text, font=font, fill=WHITE, anchor="lm")


def toolbar_layout(w: int, h: int, draw: ImageDraw.ImageDraw | None = None) -> dict[str, tuple[int, int, int, int]]:
    """Pixel rectangles of the toolbar buttons, centered at the bottom of a ``w`` x ``h`` view."""
    s = _ui_scale(h)
    if draw is None:
        draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    font = _font(round(14 * s))
    bh, gap, pad = round(39 * s), round(8 * s), round(16 * s)
    widths = [_text_w(draw, n, font) + 2 * pad for n in TOOLBAR]
    total = sum(widths) + gap * (len(widths) - 1)
    if total > w - 2 * gap:  # narrow frame: shrink the buttons to fit
        k = (w - 2 * gap - gap * (len(widths) - 1)) / sum(widths)
        widths = [int(x * k) for x in widths]
        total = sum(widths) + gap * (len(widths) - 1)
    x = (w - total) // 2
    y = h - bh - round(24 * s)
    out = {}
    for name, bw in zip(TOOLBAR, widths, strict=True):
        out[name] = (x, y, x + bw, y + bh)
        x += bw + gap
    return out


def render_panel(detections: list[Detection], height: int, *, selected: int | None = None,
                 wb_label: str = "gray-world", alpha: float = 0.25, hint: str | None = None) -> np.ndarray:
    """The Figma "Selected object" side panel as a BGR image ``height`` pixels high.

    Shows the selected detection (default: the most confident one): its class and confidence,
    a share bar, and the top-3 colors (swatch, family, shade · HEX, percent); then every object
    "in this frame" with its dominant family and confidence.
    """
    s = _ui_scale(height)
    pw = round(PANEL_W * s)
    img = Image.new("RGB", (pw, height), WHITE)
    draw = ImageDraw.Draw(img)
    m = round(25 * s)
    x2 = pw - m
    small, body = _font(round(11 * s), bold=True), _font(round(13 * s))
    draw.line((0, 0, 0, height), fill=BORDER, width=1)
    y = m
    draw.text((m, y), "SELECTED OBJECT", font=small, fill=MUTED)
    y += round(30 * s)
    if not detections:
        draw.text((m, y), "No object detected", font=_font(round(22 * s), bold=True), fill=INK)
        y += round(36 * s)
        draw.text((m, y), "Point the camera at an object.", font=body, fill=MUTED)
    else:
        idx = selected if selected is not None and 0 <= selected < len(detections) else 0
        d = detections[idx]
        draw.text((m, y), d.class_name.capitalize(), font=_font(round(26 * s), bold=True), fill=INK)
        y += round(38 * s)
        draw.text((m, y), f"Detected as “{d.class_name}” · {d.conf * 100:.0f}% confident", font=body, fill=MUTED)
        y += round(32 * s)
        shares = [] if d.color is None or d.color.is_unknown else d.color.shares[:3]
        bar_h = round(14 * s)
        draw.rounded_rectangle((m, y, x2, y + bar_h), radius=bar_h // 2, fill=TRACK_BG)
        bx = m
        for sh in shares:
            seg = round((x2 - m) * sh.percent / 100.0)
            if seg > 0:
                draw.rectangle((bx, y, min(x2, bx + seg), y + bar_h), fill=tuple(sh.rgb))
            bx += seg
        y += bar_h + round(18 * s)
        if not shares:
            draw.text((m, y), "Color: Unknown (box too small)", font=body, fill=MUTED)
            y += round(40 * s)
        sw = round(40 * s)
        for sh in shares:
            draw.rounded_rectangle((m, y, m + sw, y + sw), radius=round(8 * s), fill=tuple(sh.rgb),
                                   outline=BORDER, width=1)
            tx = m + sw + round(12 * s)
            draw.text((tx, y + round(2 * s)), sh.family, font=_font(round(15 * s), bold=True), fill=INK)
            draw.text((tx, y + round(22 * s)), f"{sh.shade} · {sh.hex}", font=_font(round(12 * s)), fill=MUTED)
            draw.text((x2, y + sw // 2), f"{sh.percent:.0f}%", font=_font(round(15 * s), bold=True), fill=INK,
                      anchor="rm")
            y += sw + round(18 * s)
    y += round(4 * s)
    draw.line((m, y, x2, y), fill=BORDER, width=1)
    y += round(18 * s)
    draw.text((m, y), "IN THIS FRAME", font=small, fill=MUTED)
    y += round(30 * s)
    for d in detections[:8]:
        fam = "Unknown" if d.color is None or d.color.is_unknown else d.color.dominant.family
        draw.text((m, y), d.class_name.capitalize(), font=_font(round(14 * s), bold=True), fill=INK)
        draw.text((x2, y), f"{fam} · {d.conf:.2f}", font=body, fill=MUTED, anchor="ra")
        y += round(35 * s)
    y += round(4 * s)
    draw.text((m, y), f"White balance: {wb_label} · smoothing α {alpha:g}", font=_font(round(12 * s)), fill=MUTED)
    if hint:
        draw.text((m, height - m), hint, font=_font(round(11 * s)), fill=MUTED, anchor="ls")
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def compose_view(annotated: np.ndarray, panel: np.ndarray) -> np.ndarray:
    """Camera view on the left, side panel on the right (same height)."""
    return np.hstack([annotated, panel])


# ----------------------------------------------------------------------------- outputs
def prediction_rows(file: str, frame_idx: int, dets: list[Detection]) -> list[dict[str, Any]]:
    """``predictions.csv`` rows (§4.5) for one frame."""
    rows = []
    for i, d in enumerate(dets):
        c = d.color
        dom = None if c is None else c.dominant
        x1, y1, x2, y2 = d.bbox
        rows.append({
            "file": file, "frame": frame_idx, "det_id": i,
            "track_id": "" if d.track_id is None else d.track_id,
            "class_name": d.class_name, "conf": f"{d.conf:.4f}",
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "dominant_family": "" if dom is None else dom.family,
            "dominant_shade": "" if dom is None else dom.shade,
            "dominant_pct": "" if dom is None else f"{dom.percent:.1f}",
            "dominant_hex": "" if dom is None else dom.hex,
            "secondary": format_secondary(c),
            "wb": "" if c is None else c.white_balance,
        })
    return rows


def write_predictions(path: Path, rows: list[dict[str, Any]], files: set[str]) -> None:
    """Merge ``rows`` into ``path``: rows of the files processed in this run replace older ones.

    So the image run and the video run of Step C5 can share one ``predictions.csv``, and
    re-running a source does not duplicate its rows.
    """
    kept: list[dict[str, Any]] = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as f:
            kept = [r for r in csv.DictReader(f) if r.get("file") not in files]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        wr.writeheader()
        wr.writerows(kept)
        wr.writerows(rows)


def rel_name(p: Path) -> str:
    """Portable, repo-relative (when possible) POSIX path for the ``file`` column."""
    try:
        return p.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return p.as_posix()


# ----------------------------------------------------------------------------- sources
def iter_sources(source: str) -> Iterator[tuple[str, Path | int]]:
    """Yield ``("image" | "video" | "camera", path_or_index)`` for a ``--source`` value."""
    if source.isdigit():
        yield "camera", int(source)
        return
    p = Path(source)
    if not p.exists():
        raise FileNotFoundError(f"source not found: {source}")
    files = sorted(x for x in p.iterdir() if x.is_file()) if p.is_dir() else [p]
    found = False
    for f in files:
        ext = f.suffix.lower()
        if ext in IMAGE_EXTS:
            found = True
            yield "image", f
        elif ext in VIDEO_EXTS:
            found = True
            yield "video", f
        elif not p.is_dir():
            raise ValueError(f"unsupported file type: {f} (images: {sorted(IMAGE_EXTS)}, videos: {sorted(VIDEO_EXTS)})")
    if not found:
        print(f"[inference] no images or videos found in {source}", file=sys.stderr)


@dataclass
class RunStats:
    """Counters for ``inference_run.json``."""

    images: int = 0
    videos: int = 0
    frames: int = 0
    detections: int = 0
    ms: list[float] = field(default_factory=list)  # detection + color time per frame

    def summary(self) -> dict[str, Any]:
        ms = np.array(self.ms) if self.ms else np.zeros(1)
        return {"n_images": self.images, "n_videos": self.videos, "n_frames": self.frames,
                "n_detections": self.detections, "ms_per_frame_mean": round(float(ms.mean()), 2),
                "ms_per_frame_p50": round(float(np.median(ms)), 2)}


# ----------------------------------------------------------------------------- app
class App:
    """Runs one ``inference.py`` invocation: sources → detect → color → annotate → save/show."""

    WIN = "Color Identifier v2"

    def __init__(self, args: argparse.Namespace) -> None:
        self.a = args
        self.model = load_model(args.weights)
        self.smoother = EMASmoother(alpha=args.alpha)
        self.save_dir = Path(args.save_dir)
        self.ann_dir = self.save_dir / "annotated"
        self.rows: list[dict[str, Any]] = []
        self.files: set[str] = set()
        self.stats = RunStats()
        self.gains: np.ndarray | None = None  # "Calibrate white" gains
        self.mirror = False
        self.selected_track: int | None = None
        self.click: tuple[int, int] | None = None
        self.quit = False
        if args.save:
            self.ann_dir.mkdir(parents=True, exist_ok=True)

    # --- per-frame -------------------------------------------------------------------------
    def process(self, frame: np.ndarray, track: bool) -> list[Detection]:
        t0 = time.perf_counter()
        dets = detect(self.model, frame, self.a.conf, self.a.iou, track, imgsz=self.a.imgsz, device=self.a.device)
        add_colors(frame, dets, white_balance=self.a.wb, gains=self.gains, smoother=self.smoother if track else None)
        self.stats.ms.append((time.perf_counter() - t0) * 1000.0)
        self.stats.frames += 1
        self.stats.detections += len(dets)
        return dets

    def wb_label(self) -> str:
        if self.gains is not None:
            return "calibrated white"
        return {"grayworld": "gray-world", "whitepatch": "white-patch", "none": "off"}[self.a.wb]

    def selected_index(self, dets: list[Detection]) -> int | None:
        if not dets:
            return None
        if self.selected_track is not None:
            for i, d in enumerate(dets):
                if d.track_id == self.selected_track:
                    return i
        return 0  # most confident

    def render(self, frame: np.ndarray, dets: list[Detection], status: str | None, *, live: bool,
               paused: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Return (annotated camera view, composed view with side panel)."""
        sel = self.selected_index(dets)
        active = {n for n, on in (("Freeze", paused), ("Mirror", self.mirror),
                                  ("Calibrate white", self.gains is not None)) if on}
        ann = annotate(frame, dets, status=status, paused=paused, toolbar=live, active=active, selected=sel)
        hint = "Keys: F freeze · C calibrate · S switch · M mirror · P save · Q quit" if live else None
        panel = render_panel(dets, ann.shape[0], selected=sel, wb_label=self.wb_label(), alpha=self.a.alpha,
                             hint=hint)
        return ann, compose_view(ann, panel)

    # --- display + input -------------------------------------------------------------------
    def _on_mouse(self, event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            self.click = (x, y)

    def open_window(self) -> None:
        cv2.namedWindow(self.WIN, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.WIN, self._on_mouse)

    def take_click(self, view_w: int, view_h: int, dets: list[Detection]) -> str | None:
        """Turn a pending click into a toolbar key, or select the clicked box."""
        if self.click is None:
            return None
        x, y = self.click
        self.click = None
        for name, (x1, y1, x2, y2) in toolbar_layout(view_w, view_h).items():
            if x1 <= x <= x2 and y1 <= y <= y2:
                return TOOL_KEYS[name]
        hits = [d for d in dets if d.bbox[0] <= x <= d.bbox[2] and d.bbox[1] <= y <= d.bbox[3]]
        if hits:  # smallest box under the cursor
            d = min(hits, key=lambda d: (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]))
            self.selected_track = d.track_id
            if d.track_id is None:
                print("[inference] tip: run with --track to keep a clicked object selected")
        return None

    def save_snapshot(self, img: np.ndarray, tag: str) -> Path:
        self.ann_dir.mkdir(parents=True, exist_ok=True)
        out = self.ann_dir / f"snapshot_{tag}_{time.strftime('%Y%m%d_%H%M%S')}.png"
        cv2.imwrite(str(out), img)
        print(f"[inference] saved {out}")
        return out

    # --- sources ---------------------------------------------------------------------------
    def run_image(self, path: Path) -> None:
        frame = cv2.imread(str(path))
        if frame is None:
            print(f"[inference] could not read image {path}, skipped", file=sys.stderr)
            return
        self.stats.images += 1
        name = rel_name(path)
        self.files.add(name)
        dets = self.process(frame, track=False)
        self.rows += prediction_rows(name, 0, dets)
        ann, view = self.render(frame, dets, f"{len(dets)} object{'s' * (len(dets) != 1)}", live=False)
        if self.a.save:
            cv2.imwrite(str(self.ann_dir / f"{path.stem}.jpg"), view if self.a.panel else ann)
        print(f"[inference] {name}: " + ("; ".join(format_label(d) for d in dets) or "no objects"))
        if self.a.show:
            cv2.imshow(self.WIN, view)
            if (cv2.waitKey(0) & 0xFF) in (ord("q"), 27):
                self.quit = True

    def run_video(self, path: Path) -> None:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            print(f"[inference] could not open video {path}, skipped", file=sys.stderr)
            return
        self.stats.videos += 1
        name = rel_name(path)
        self.files.add(name)
        reset_tracker(self.model)
        self.smoother.reset()
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
        writer = None
        idx, fps = 0, 0.0
        while not self.quit:
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.perf_counter()
            dets = self.process(frame, track=self.a.track)
            fps = _ema_fps(fps, time.perf_counter() - t0)
            self.rows += prediction_rows(name, idx, dets)
            ann, view = self.render(frame, dets, f"Video · {fps:.0f} FPS · {len(dets)} objects", live=False)
            out = view if self.a.panel else ann
            if self.a.save:
                if writer is None:
                    oh, ow = out.shape[:2]
                    writer = cv2.VideoWriter(str(self.ann_dir / f"{path.stem}.mp4"),
                                             cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (ow, oh))
                writer.write(out)
            if self.a.show:
                cv2.imshow(self.WIN, view)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    self.quit = True
            idx += 1
        cap.release()
        if writer is not None:
            writer.release()
        print(f"[inference] {name}: {idx} frames")

    def run_camera(self, index: int) -> None:
        """Live webcam view: the detector replaces the midterm's Sampling Zone."""
        if not self.a.show:
            raise SystemExit("webcam mode needs --show (there is no output to save without a window)")
        cam, cap = index, cv2.VideoCapture(index)
        if not cap.isOpened():
            raise SystemExit(f"could not open camera {index}")
        frozen: tuple[np.ndarray, list[Detection]] | None = None
        fps, t_last = 0.0, time.perf_counter()
        while not self.quit:
            if frozen is None:
                ok, raw = cap.read()
                if not ok:
                    print("[inference] camera read failed", file=sys.stderr)
                    break
                frame = cv2.flip(raw, 1) if self.mirror else raw
                dets = self.process(frame, track=self.a.track)
                now = time.perf_counter()
                fps, t_last = _ema_fps(fps, now - t_last), now
            else:
                frame, dets = frozen
            n = len(dets)
            status = f"{'Paused' if frozen else 'Live'} · {fps:.0f} FPS · {n} object{'s' * (n != 1)}"
            ann, view = self.render(frame, dets, status, live=True, paused=frozen is not None)
            cv2.imshow(self.WIN, view)
            key = cv2.waitKey(1) & 0xFF
            k = chr(key).lower() if key != 255 else (self.take_click(ann.shape[1], ann.shape[0], dets) or "")
            if key == 27 or k == "q" or cv2.getWindowProperty(self.WIN, cv2.WND_PROP_VISIBLE) < 1:
                break
            if k == "f":
                frozen = None if frozen else (frame, dets)
            elif k == "c":
                if self.gains is not None:
                    self.gains = None
                    print("[inference] white calibration cleared")
                else:
                    self.gains = estimate_gains(frame, "whitepatch")
                    print("[inference] " + ("calibrated white from this frame" if self.gains is not None else
                                            "calibration failed: show a white or gray surface and try again"))
                self.smoother.reset()
            elif k == "m":
                self.mirror = not self.mirror
                self.smoother.reset()
            elif k == "p":
                self.save_snapshot(view, "camera")
            elif k == "s":
                nxt = cv2.VideoCapture(cam + 1)
                if nxt.isOpened():
                    cap.release()
                    cap, cam = nxt, cam + 1
                else:
                    nxt.release()
                    if cam != index:
                        cap.release()
                        cap, cam = cv2.VideoCapture(index), index
                print(f"[inference] camera {cam}")
                reset_tracker(self.model)
                self.smoother.reset()
                frozen = None
        cap.release()

    def run(self) -> int:
        if self.a.show:
            self.open_window()
        for kind, src in iter_sources(self.a.source):
            if self.quit:
                break
            if kind == "image":
                self.run_image(src)
            elif kind == "video":
                self.run_video(src)
            else:
                self.run_camera(src)
        if self.a.show:
            cv2.destroyAllWindows()
        self.finish()
        return 0

    def finish(self) -> None:
        if self.a.csv:
            write_predictions(self.save_dir / "predictions.csv", self.rows, self.files)
            print(f"[inference] wrote {len(self.rows)} rows to {self.save_dir / 'predictions.csv'}")
        if self.a.save or self.a.csv:
            self.save_dir.mkdir(parents=True, exist_ok=True)
            info = {"weights": self.a.weights, "source": self.a.source, "conf": self.a.conf, "iou": self.a.iou,
                    "imgsz": self.a.imgsz, "track": self.a.track, "white_balance": self.a.wb,
                    "device": _device_name(self.model), "platform": platform.platform(),
                    **self.stats.summary()}
            (self.save_dir / "inference_run.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        s = self.stats.summary()
        print(f"[inference] {s['n_frames']} frames, {s['n_detections']} detections, "
              f"{s['ms_per_frame_mean']} ms/frame (detect + color)")


def _ema_fps(prev: float, dt: float) -> float:
    cur = 1.0 / max(dt, 1e-6)
    return cur if prev == 0 else 0.9 * prev + 0.1 * cur


def _device_name(model: YOLO) -> str:
    try:
        import torch  # noqa: PLC0415

        dev = next(model.model.parameters()).device
        if dev.type == "cuda":
            return torch.cuda.get_device_name(dev)
        return f"cpu ({platform.processor() or platform.machine()})"
    except Exception:  # noqa: BLE001 - informational only
        return "unknown"


# ----------------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    """Command-line interface (ai/CLAUDE.md §4.4)."""
    ap = argparse.ArgumentParser(
        description="YOLOv8 object detection + color naming for colorblind users (v2).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog="Live keys with --show: F freeze, C calibrate white, S switch camera, M mirror, "
               "P save snapshot, Q/Esc quit. Click a box to select it, or click a toolbar button.",
    )
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS,
                    help="YOLOv8 weights; use yolov8s.pt only for development before weights/best.pt exists")
    ap.add_argument("--source", required=True, help="image, folder (images + videos), video file, or webcam index (0)")
    ap.add_argument("--conf", type=float, default=0.25, help="minimum detection confidence (0-1)")
    ap.add_argument("--iou", type=float, default=0.5, help="NMS IoU threshold")
    ap.add_argument("--imgsz", type=int, default=640, help="inference image size (pixels)")
    ap.add_argument("--device", default=None, help="'cpu', '0' for the first GPU; default: automatic")
    ap.add_argument("--save-dir", default="results/unseen", help="output folder (annotated/, predictions.csv)")
    ap.add_argument("--csv", action="store_true", help="write/merge <save-dir>/predictions.csv (schema §4.5)")
    ap.add_argument("--show", action="store_true", help="open a window with the overlay and side panel")
    ap.add_argument("--track", action="store_true",
                    help="ByteTrack ids for videos/webcam, with per-object color smoothing")
    ap.add_argument("--wb", choices=["grayworld", "whitepatch", "none"], default="grayworld",
                    help="white balance mode for the color pipeline")
    ap.add_argument("--alpha", type=float, default=0.25, help="EMA smoothing weight of the newest frame (--track)")
    ap.add_argument("--panel", action="store_true", help="also put the side panel in saved images/videos")
    ap.add_argument("--no-save", dest="save", action="store_false", help="do not save annotated images/videos")
    return ap


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    args = build_parser().parse_args(argv)
    try:
        app = App(args)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    try:
        return app.run()
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
