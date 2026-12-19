"""Score unseen-set predictions against the manifest -> results/unseen/ (Step C5).

Inputs:

* ``--pred``: ``results/unseen/predictions.csv`` written by ``inference.py --csv`` (§4.5).
* ``--manifest``: ``test_media/unseen/manifest.csv``, one row per ground-truth (GT) object (§4.5).
* ``--runs``: the ``run_*.json`` timing files that ``inference.py`` wrote (renamed per run).

The manifest has **no boxes**, only "this file contains a <class> whose main color is
<family>". Matching is therefore by class within a file:

**Images.** For each file, the predictions of a class are matched to that file's GT rows of
the same class in descending confidence order, one prediction per GT object. A GT object
with no prediction of its class is a **miss**. Every prediction left over is a **false
positive** (a wrong class, a duplicate box on the same object, or anything in a negative or
out-of-distribution scene). Because there are no GT boxes, a correctly labeled box that sits
on the wrong object still counts as a hit; ``docs/sections/03_testing.md`` lists the cases
where that happened.

**Videos.** A GT object counts as detected if its class is predicted in at least
``--min-frames`` frames (default 15 = 0.5 s at 30 fps), which ignores one-frame flicker.
Its color comes from the longest track of that class: top-1 is the most frequent dominant
family over the track, top-2 also accepts the most frequent first secondary family. Each
track of a class that is *not* in the video's GT and lasts at least ``--min-frames`` frames
is one false positive. Shorter tracks are reported as flicker, not as false positives.

**Colors** are scored on detected GT objects only. Top-1 is correct if the dominant family
equals ``expected_color_family`` or the ``also_ok=<Family>`` given at the start of the
manifest notes. Top-2 is correct if either of the two reported families matches.

Outputs (``--out``): ``summary.json`` (§4.5, plus breakdown keys), ``per_object.csv``
(one row per GT object), ``false_positives.csv``, ``confidence_hist.png`` and
``failure_gallery.png``.

Usage::

    python scripts/score_unseen.py --pred results/unseen/predictions.csv \\
        --manifest test_media/unseen/manifest.csv --out results/unseen
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

MIDTERM_BASELINE_ACC = 0.83  # midterm report: 5/6 trials correct
ALSO_OK = re.compile(r"also_ok=([A-Za-z]+)")


@dataclass
class GT:
    """One ground-truth object from the manifest."""

    file: str
    media_type: str
    lighting: str
    cls: str
    color: str
    also_ok: str
    failure_case: bool
    notes: str
    # filled by scoring
    detected: bool = False
    conf: float | None = None
    pred_family: str = ""
    pred_pct: str = ""
    second_family: str = ""
    frames: int = 0
    bbox: tuple[int, int, int, int] | None = None

    def accepted(self) -> set[str]:
        return {self.color} | ({self.also_ok} if self.also_ok else set())

    @property
    def top1(self) -> bool:
        return self.detected and self.pred_family in self.accepted()

    @property
    def top2(self) -> bool:
        return self.detected and bool({self.pred_family, self.second_family} & self.accepted())


@dataclass
class FP:
    """One false positive (image box or video track)."""

    file: str
    media_type: str
    cls: str
    conf: float
    family: str
    frames: int
    reason: str
    bbox: tuple[int, int, int, int] | None = None
    frame: int | None = None  # video: a frame where the track is shown


@dataclass
class Scores:
    gts: list[GT] = field(default_factory=list)
    fps: list[FP] = field(default_factory=list)
    flicker: int = 0
    conf_tp: list[float] = field(default_factory=list)  # per detection (image box / video frame)
    conf_fp: list[float] = field(default_factory=list)


# ----------------------------------------------------------------------------- loading
def load_manifest(path: Path) -> list[GT]:
    """Read the manifest; rows with ``expected_class == none`` are scenes without a GT object."""
    out = []
    with path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            m = ALSO_OK.search(r.get("notes", "") or "")
            out.append(GT(file=r["file"], media_type=r["media_type"], lighting=r["lighting"],
                          cls=r["expected_class"], color=r["expected_color_family"],
                          also_ok=m.group(1) if m else "", failure_case=r["is_midterm_failure_case"] == "yes",
                          notes=r.get("notes", "") or ""))
    return out


def load_predictions(path: Path) -> dict[str, list[dict[str, str]]]:
    by_file: dict[str, list[dict[str, str]]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            by_file[r["file"]].append(r)
    return by_file


def first_secondary(sec: str) -> str:
    """``"Gray:6.9;Red:2.0"`` -> ``"Gray"``."""
    return sec.split(";")[0].split(":")[0] if sec else ""


def box(r: dict[str, str]) -> tuple[int, int, int, int]:
    return int(r["x1"]), int(r["y1"]), int(r["x2"]), int(r["y2"])


# ----------------------------------------------------------------------------- scoring
def score_image(file: str, rows: list[dict[str, str]], gts: list[GT], s: Scores) -> None:
    preds = sorted(rows, key=lambda r: -float(r["conf"]))
    used: set[int] = set()
    for g in gts:
        if g.cls == "none":
            continue
        for i, r in enumerate(preds):
            if i not in used and r["class_name"] == g.cls:
                used.add(i)
                g.detected, g.conf, g.frames, g.bbox = True, float(r["conf"]), 1, box(r)
                g.pred_family, g.pred_pct = r["dominant_family"], r["dominant_pct"]
                g.second_family = first_secondary(r["secondary"])
                s.conf_tp.append(g.conf)
                break
    expected = {g.cls for g in gts}
    for i, r in enumerate(preds):
        if i in used:
            continue
        if r["class_name"] in expected:
            reason = "duplicate box"
        elif expected == {"none"}:
            reason = "nothing to detect" if all(g.color == "none" for g in gts) else "out-of-distribution object"
        else:
            reason = "wrong class"
        s.fps.append(FP(file, "image", r["class_name"], float(r["conf"]), r["dominant_family"], 1, reason, box(r)))
        s.conf_fp.append(float(r["conf"]))


def score_video(file: str, rows: list[dict[str, str]], gts: list[GT], s: Scores, min_frames: int) -> None:
    by_class: dict[str, set[str]] = defaultdict(set)
    tracks: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        by_class[r["class_name"]].add(r["frame"])
        tracks[(r["class_name"], r["track_id"])].append(r)
    expected = {g.cls for g in gts}
    for g in gts:
        n = len(by_class.get(g.cls, ()))
        g.frames = n
        if n < min_frames:
            continue
        longest = max((t for (c, _), t in tracks.items() if c == g.cls), key=len)
        g.detected = True
        g.conf = float(np.mean([float(r["conf"]) for r in longest]))
        g.pred_family = Counter(r["dominant_family"] for r in longest).most_common(1)[0][0]
        sec = Counter(first_secondary(r["secondary"]) for r in longest if r["secondary"])
        g.second_family = sec.most_common(1)[0][0] if sec else ""
        pct = [float(r["dominant_pct"]) for r in longest if r["dominant_family"] == g.pred_family]
        g.pred_pct = f"{np.mean(pct):.1f}"
    for r in rows:
        (s.conf_tp if r["class_name"] in expected else s.conf_fp).append(float(r["conf"]))
    for (c, _tid), t in sorted(tracks.items()):
        if c in expected:
            continue
        if len(t) < min_frames:
            s.flicker += 1
            continue
        mid = t[len(t) // 2]
        s.fps.append(FP(file, "video", c, float(np.mean([float(r["conf"]) for r in t])),
                        Counter(r["dominant_family"] for r in t).most_common(1)[0][0], len(t),
                        "wrong class track", box(mid), int(mid["frame"])))


def score(manifest: list[GT], preds: dict[str, list[dict[str, str]]], min_frames: int) -> Scores:
    s = Scores(gts=manifest)
    files: dict[str, list[GT]] = defaultdict(list)
    for g in manifest:
        files[g.file].append(g)
    unknown = sorted(set(preds) - set(files))
    if unknown:
        print(f"[score] WARN: {len(unknown)} predicted files are not in the manifest: {unknown[:3]}", file=sys.stderr)
    for file, gts in files.items():
        if gts[0].media_type == "video":
            score_video(file, preds.get(file, []), gts, s, min_frames)
        else:
            score_image(file, preds.get(file, []), gts, s)
    return s


# ----------------------------------------------------------------------------- summary
def frac(num: int, den: int) -> float:
    return round(num / den, 4) if den else 0.0


def breakdown(gts: list[GT], key: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for k in sorted({getattr(g, key) for g in gts}):
        sub = [g for g in gts if getattr(g, key) == k]
        det = [g for g in sub if g.detected]
        out[k] = {"gt": len(sub), "detected": len(det), "det_recall": frac(len(det), len(sub)),
                  "color_top1": sum(g.top1 for g in det), "color_top2": sum(g.top2 for g in det)}
    return out


def load_runs(paths: list[Path]) -> tuple[float, str, dict[str, Any]]:
    """Frame-weighted CPU ms/frame over the batch runs, the device string, and per-run detail."""
    total_ms = total_frames = 0.0
    device = "unknown"
    detail: dict[str, Any] = {}
    for p in paths:
        if not p.exists():
            print(f"[score] WARN: run file missing: {p}", file=sys.stderr)
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        detail[p.stem] = {k: d.get(k) for k in ("source", "track", "n_frames", "ms_per_frame_mean", "ms_per_frame_p50")}
        if d.get("source") != "0":  # webcam runs are reported, not averaged in
            total_ms += d["ms_per_frame_mean"] * d["n_frames"]
            total_frames += d["n_frames"]
        device = d.get("device", device)
    return (round(total_ms / total_frames, 2) if total_frames else 0.0), device, detail


def summarize(s: Scores, n_images: int, n_videos: int, runs: list[Path], weights: str) -> dict[str, Any]:
    objs = [g for g in s.gts if g.cls != "none"]
    det = [g for g in objs if g.detected]
    obj_conf = [g.conf for g in det if g.conf is not None]
    ms, device, run_detail = load_runs(runs)
    return {
        "weights": weights,
        "n_images": n_images,
        "n_videos": n_videos,
        "n_gt_objects": len(objs),
        "det_recall": frac(len(det), len(objs)),
        "false_positives": len(s.fps),
        "mean_conf": round(float(np.mean(obj_conf)), 4) if obj_conf else 0.0,
        "color_top1_acc": frac(sum(g.top1 for g in det), len(det)),
        "color_top2_acc": frac(sum(g.top2 for g in det), len(det)),
        "midterm_baseline_acc": MIDTERM_BASELINE_ACC,
        "cpu_ms_per_frame": ms,
        "device": device,
        # --- breakdown (beyond the §4.5 keys) ---
        "n_detected": len(det),
        "n_color_top1": sum(g.top1 for g in det),
        "n_color_top2": sum(g.top2 for g in det),
        "conf_std": round(float(np.std(obj_conf)), 4) if obj_conf else 0.0,
        "conf_min": round(min(obj_conf), 4) if obj_conf else 0.0,
        "conf_max": round(max(obj_conf), 4) if obj_conf else 0.0,
        "mean_conf_fp": round(float(np.mean([f.conf for f in s.fps])), 4) if s.fps else 0.0,
        "false_positives_by_media": dict(Counter(f.media_type for f in s.fps)),
        "video_flicker_tracks": s.flicker,
        "by_media": breakdown(objs, "media_type"),
        "by_lighting": breakdown(objs, "lighting"),
        "by_class": breakdown(objs, "cls"),
        "runs": run_detail,
        "notes": ("Matching is by class within a file (the manifest has no boxes). mean_conf is over detected "
                  "GT objects (images: matched box; videos: mean over the longest track). cpu_ms_per_frame is "
                  "the frame-weighted mean of detection + color time over the batch image and video runs."),
    }


# ----------------------------------------------------------------------------- outputs
def write_tables(s: Scores, out: Path) -> None:
    with (out / "per_object.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "media_type", "lighting", "expected_class", "expected_color_family", "also_ok",
                    "is_midterm_failure_case", "detected", "frames", "conf", "pred_family", "pred_pct",
                    "second_family", "color_top1", "color_top2"])
        for g in s.gts:
            w.writerow([g.file, g.media_type, g.lighting, g.cls, g.color, g.also_ok, "yes" if g.failure_case else "no",
                        int(g.detected), g.frames, "" if g.conf is None else f"{g.conf:.4f}", g.pred_family,
                        g.pred_pct, g.second_family, int(g.top1), int(g.top2)])
    with (out / "false_positives.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "media_type", "class_name", "conf", "dominant_family", "frames", "reason"])
        for p in s.fps:
            w.writerow([p.file, p.media_type, p.cls, f"{p.conf:.4f}", p.family, p.frames, p.reason])


def plot_confidence(s: Scores, path: Path, conf_thr: float) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    bins = np.linspace(0, 1, 21)
    ax.hist(s.conf_tp, bins=bins, alpha=0.75, color="#2563EB",
            label=f"expected class in file (n={len(s.conf_tp)})")
    ax.hist(s.conf_fp, bins=bins, alpha=0.75, color="#DC2626",
            label=f"class not in file (n={len(s.conf_fp)})")
    ax.axvline(conf_thr, color="black", ls="--", lw=1, label=f"--conf {conf_thr}")
    ax.set_yscale("log")
    ax.set_title("Detection confidence on unseen media (weights/best.pt)\n"
                 "per image box and per video frame")
    ax.set_xlabel("confidence")
    ax.set_ylabel("detections (log scale)")
    ax.set_xlim(0, 1)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _tile(img: np.ndarray, caption: list[str], size: int = 420) -> np.ndarray:
    h, w = img.shape[:2]
    s = size / max(h, w)
    img = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    cap_h = 22 * len(caption) + 10
    tile = np.full((size + cap_h, size, 3), 255, np.uint8)
    y0, x0 = (size - img.shape[0]) // 2, (size - img.shape[1]) // 2
    tile[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
    for i, line in enumerate(caption):
        cv2.putText(tile, line, (8, size + 22 * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 180) if i == 0 else (40, 40, 40), 1, cv2.LINE_AA)
    return tile


def _frame(ann_dir: Path, file: str, frame: int | None = None) -> np.ndarray | None:
    p = ann_dir / Path(file).name
    if not p.exists():
        return None
    if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}:
        cap = cv2.VideoCapture(str(p))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame if frame is not None else n // 2)
        ok, img = cap.read()
        cap.release()
        return img if ok else None
    return cv2.imread(str(p))


def failure_gallery(s: Scores, ann_dir: Path, path: Path, per_kind: int = 4) -> int:
    """Up to ``per_kind`` tiles each of misses (distinct classes, worst recall first), false positives
    (distinct files, highest confidence first) and color errors (distinct classes)."""
    items: list[tuple[str, int | None, list[str]]] = []
    seen: set[tuple[str, str]] = set()
    count: Counter[str] = Counter()

    def add(kind: str, key: str, file: str, frame: int | None, lines: list[str]) -> None:
        if (kind, key) not in seen and count[kind] < per_kind:
            seen.add((kind, key))
            count[kind] += 1
            items.append((file, frame, lines))

    objs = [g for g in s.gts if g.cls != "none"]
    recall = {c: np.mean([g.detected for g in objs if g.cls == c]) for c in {g.cls for g in objs}}
    for g in sorted((g for g in objs if not g.detected), key=lambda g: recall[g.cls]):
        add("miss", g.cls, g.file, None, [f"MISS: {g.cls} ({g.lighting})", Path(g.file).name])
    for p in sorted(s.fps, key=lambda p: -p.conf):
        add("fp", p.file, p.file, p.frame,
            [f"FALSE POS: {p.cls} {p.conf:.2f}", f"{Path(p.file).name}: {p.reason}"])
    for g in objs:
        if g.detected and not g.top1:
            add("color", g.cls, g.file, None,
                [f"COLOR: {g.cls} -> {g.pred_family} {g.pred_pct}%",
                 f"{Path(g.file).name}: expected {g.color} ({g.lighting})"])
    tiles = [_tile(img, lines) for file, frame, lines in items if (img := _frame(ann_dir, file, frame)) is not None]
    if not tiles:
        return 0
    cols = 4
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    grid = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    title = np.full((50, grid.shape[1], 3), 255, np.uint8)
    cv2.putText(title, "Unseen-set failures (weights/best.pt, conf 0.25): misses, false positives, color errors",
                (10, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.imwrite(str(path), np.vstack([title, grid]))
    return len(items)


# ----------------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--pred", default="results/unseen/predictions.csv", help="inference.py --csv output")
    ap.add_argument("--manifest", default="test_media/unseen/manifest.csv", help="ground-truth manifest (§4.5)")
    ap.add_argument("--out", default="results/unseen", help="output folder")
    ap.add_argument("--annotated", default=None,
                    help="annotated media folder for the gallery (default: <out>/annotated)")
    ap.add_argument("--runs", nargs="*", default=None,
                    help="inference run JSONs for CPU timing (default: <out>/run_*.json)")
    ap.add_argument("--weights", default="weights/best.pt", help="weights the predictions came from")
    ap.add_argument("--min-frames", type=int, default=15, help="video: frames a class/track needs to count")
    ap.add_argument("--conf", type=float, default=0.25, help="confidence threshold used at inference (for the plot)")
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for p in (Path(a.pred), Path(a.manifest)):
        if not p.exists():
            print(f"error: not found: {p}", file=sys.stderr)
            return 2
    manifest = load_manifest(Path(a.manifest))
    s = score(manifest, load_predictions(Path(a.pred)), a.min_frames)
    n_images = len({g.file for g in manifest if g.media_type == "image"})
    n_videos = len({g.file for g in manifest if g.media_type == "video"})
    runs = [Path(p) for p in a.runs] if a.runs is not None else sorted(out.glob("run_*.json"))
    summary = summarize(s, n_images, n_videos, runs, a.weights)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_tables(s, out)
    plot_confidence(s, out / "confidence_hist.png", a.conf)
    n = failure_gallery(s, Path(a.annotated) if a.annotated else out / "annotated", out / "failure_gallery.png")
    print(f"[score] {summary['n_detected']}/{summary['n_gt_objects']} GT objects detected "
          f"(recall {summary['det_recall']}), {summary['false_positives']} false positives, "
          f"color top-1 {summary['n_color_top1']}/{summary['n_detected']} ({summary['color_top1_acc']}), "
          f"top-2 {summary['color_top2_acc']}, {summary['cpu_ms_per_frame']} ms/frame; gallery: {n} tiles")
    return 0


if __name__ == "__main__":
    sys.exit(main())
