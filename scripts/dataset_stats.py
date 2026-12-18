"""Split / class / bounding-box statistics for a YOLOv8 export -> results/dataset/.

Step A3 (Dev A). Reads ``<dataset>/data.yaml`` and every ``{train,valid,test}/labels/*.txt``
and writes (ai/CLAUDE.md §4.5, §4.6):

- ``stats.json``: per-split image and instance counts, instances per class (overall and per
  split), bbox area percentiles, and a label-error count with the offending files listed;
- ``class_distribution.png``: instances per class, one bar per split, counts on the bars;
- ``bbox_size_hist.png``: histogram of box area as % of the 640x640 image (log x axis);
- ``tree.txt``: the folder layout, at most ``--tree-files`` files listed per folder.

A label file counts as an error when it is missing for an image, has no image, is empty,
has a line that is not ``class xc yc w h``, has a class id outside ``0..nc-1``, has a value
outside 0-1, a non-positive width/height, or a box that sticks out of the image.

CPU only, no ultralytics needed::

    python scripts/dataset_stats.py --dataset datasets/colorid-objects-v1 --out results/dataset
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover
    sys.exit("pyyaml is not installed: pip install -r requirements-final.txt")

SPLITS = ("train", "valid", "test")
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
EDGE_TOL = 1e-3  # rounding slack for boxes touching the image edge
SOURCE_URL = "https://cocodataset.org"
LICENSE = "COCO 2017 annotations CC BY 4.0; images under the Flickr terms of use"
# Validated categorical slots 1-3 (one per split) and text inks; see dataviz palette.
SPLIT_COLORS = {"train": "#257de0", "valid": "#f47230", "test": "#00b894"}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=Path("datasets/colorid-objects-v1"),
                    help="YOLOv8 export folder holding data.yaml and train/ valid/ test/")
    ap.add_argument("--out", type=Path, default=Path("results/dataset"), help="output folder")
    ap.add_argument("--name", default=None, help="dataset name in stats.json (default: the folder name)")
    ap.add_argument("--source-url", default=SOURCE_URL, help="dataset source URL for stats.json")
    ap.add_argument("--license", default=LICENSE, help="license text for stats.json")
    ap.add_argument("--tree-files", type=int, default=3, help="max files listed per folder in tree.txt")
    ap.add_argument("--no-plots", action="store_true", help="skip the two PNGs (stats.json and tree.txt only)")
    return ap.parse_args(argv)


def read_names(dataset: Path) -> list[str]:
    """Class names, in id order, from ``<dataset>/data.yaml``."""
    cfg = yaml.safe_load((dataset / "data.yaml").read_text(encoding="utf-8")) or {}
    names = cfg.get("names")
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=int)]
    if not isinstance(names, list) or not names:
        sys.exit(f"{dataset / 'data.yaml'}: no class names")
    if "nc" in cfg and int(cfg["nc"]) != len(names):
        sys.exit(f"{dataset / 'data.yaml'}: nc={cfg['nc']} but {len(names)} names")
    return [str(n) for n in names]


def check_line(line: str, nc: int) -> tuple[int, float] | str:
    """Parse one label line -> (class id, area fraction), or an error message."""
    parts = line.split()
    if len(parts) != 5:
        return f"{len(parts)} fields (expected 5; polygon/segment labels are not boxes)"
    try:
        cls_f = float(parts[0])
        xc, yc, w, h = (float(p) for p in parts[1:])
    except ValueError:
        return "non-numeric value"
    if not cls_f.is_integer() or not 0 <= int(cls_f) < nc:
        return f"class id {parts[0]} outside 0..{nc - 1}"
    if not all(0.0 <= v <= 1.0 for v in (xc, yc, w, h)):
        return "value outside 0-1"
    if w <= 0 or h <= 0:
        return "non-positive width/height"
    if xc - w / 2 < -EDGE_TOL or xc + w / 2 > 1 + EDGE_TOL or yc - h / 2 < -EDGE_TOL or yc + h / 2 > 1 + EDGE_TOL:
        return "box extends outside the image"
    return int(cls_f), w * h


def scan_split(dataset: Path, split: str, names: list[str]) -> dict:
    """Count images, instances, classes and box areas of one split; collect label errors."""
    img_dir, lbl_dir = dataset / split / "images", dataset / split / "labels"
    if not img_dir.is_dir() or not lbl_dir.is_dir():
        sys.exit(f"missing {img_dir} or {lbl_dir}: is this a YOLOv8 export?")
    images = {p.stem: p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT}
    labels = {p.stem: p for p in lbl_dir.glob("*.txt")}
    per_class: Counter[str] = Counter()
    areas: list[float] = []
    errors: list[dict] = []

    def err(path: Path, msg: str) -> None:
        errors.append({"file": path.relative_to(dataset).as_posix(), "error": msg})

    for stem in sorted(images.keys() - labels.keys()):
        err(images[stem], "image has no label file")
    for stem in sorted(labels.keys() - images.keys()):
        err(labels[stem], "label file has no image")
    for stem in sorted(labels.keys() & images.keys()):
        lines = [ln for ln in labels[stem].read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            err(labels[stem], "empty label file")
        for i, line in enumerate(lines, 1):
            res = check_line(line, len(names))
            if isinstance(res, str):
                err(labels[stem], f"line {i}: {res}")
                continue
            per_class[names[res[0]]] += 1
            areas.append(100.0 * res[1])
    return {"images": len(images), "instances": sum(per_class.values()),
            "per_class": {n: per_class.get(n, 0) for n in names}, "areas": areas, "errors": errors}


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolated percentile (numpy's default method) without numpy."""
    s = sorted(values)
    if not s:
        return 0.0
    pos = (len(s) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def write_tree(dataset: Path, out: Path, max_files: int) -> None:
    """Write the export's folder layout with file counts, listing a few files per folder."""
    lines = [f"{dataset.name}/"]

    def walk(folder: Path, prefix: str) -> None:
        dirs = sorted(p for p in folder.iterdir() if p.is_dir())
        files = sorted(p for p in folder.iterdir() if p.is_file())
        entries: list[tuple[str, Path | None]] = [(d.name + "/", d) for d in dirs]
        entries += [(f.name, None) for f in files[:max_files]]
        if len(files) > max_files:
            entries.append((f"... ({len(files) - max_files} more, {len(files)} files in total)", None))
        for i, (label, sub) in enumerate(entries):
            last = i == len(entries) - 1
            lines.append(f"{prefix}{'└── ' if last else '├── '}{label}")
            if sub is not None:
                walk(sub, prefix + ("    " if last else "│   "))

    walk(dataset, "")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _style(ax) -> None:
    """Recessive axes and grid, text in text inks."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT_2, labelcolor=TEXT)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_class_distribution(scans: dict, names: list[str], title: str, out: Path) -> None:
    """Grouped bars: instances per class, one bar per split, the count above each bar."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 6), dpi=150)
    width = 0.26
    for j, split in enumerate(SPLITS):
        counts = [scans[split]["per_class"][n] for n in names]
        xs = [i + (j - 1) * width for i in range(len(names))]
        bars = ax.bar(xs, counts, width - 0.03, color=SPLIT_COLORS[split],
                      label=f"{split} ({scans[split]['instances']:,} boxes"
                      + (", incl. augmented copies)" if split == "train" else ")"))
        ax.bar_label(bars, labels=[f"{c:,}" for c in counts], padding=2, fontsize=8, color=TEXT)
    totals = [sum(scans[s]["per_class"][n] for s in SPLITS) for n in names]
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([f"{n}\n(total {t:,})" for n, t in zip(names, totals, strict=True)], fontsize=9)
    ax.set_xlabel("Class (id order 0-7)", color=TEXT)
    ax.set_ylabel("Instances (bounding boxes)", color=TEXT)
    ax.set_title(title, color=TEXT, fontsize=13, loc="left")
    _style(ax)
    ax.legend(frameon=False, title="Split", labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_bbox_hist(areas: list[float], pct: dict, title: str, out: Path) -> None:
    """Histogram of box area (% of image) on a log x axis with p10/p50/p90 marked."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=150)
    lo, hi = max(min(areas), 1e-2), max(max(areas), 1.0)
    bins = np.logspace(np.log10(lo), np.log10(hi), 40)
    ax.hist(areas, bins=bins, color=SPLIT_COLORS["train"], edgecolor="white", linewidth=1)
    ax.set_xscale("log")
    ticks = [t for t in (0.2, 0.5, 1, 2, 5, 10, 20, 50, 100) if bins[0] <= t <= bins[-1] * 1.05]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}%" for t in ticks])
    ax.minorticks_off()
    for key, style in (("p10", ":"), ("p50", "--"), ("p90", ":")):
        ax.axvline(pct[key], color=TEXT_2, linestyle=style, linewidth=1.2)
        ax.annotate(f"{key} = {pct[key]:.2f}%", (pct[key], 1.0), xycoords=("data", "axes fraction"),
                    xytext=(4, -12), textcoords="offset points", fontsize=9, color=TEXT)
    ax.set_xlabel("Box area as % of the 640×640 image (log scale)", color=TEXT)
    ax.set_ylabel("Number of boxes", color=TEXT)
    ax.set_title(title, color=TEXT, fontsize=13, loc="left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    """Scan the export, write stats.json, tree.txt and the plots; return 1 on label errors."""
    args = parse_args(argv)
    dataset: Path = args.dataset
    if not (dataset / "data.yaml").is_file():
        sys.exit(f"{dataset / 'data.yaml'} not found. Download/unzip the export first (see notebook 01).")
    names = read_names(dataset)
    scans = {s: scan_split(dataset, s, names) for s in SPLITS}
    areas = [a for s in SPLITS for a in scans[s]["areas"]]
    errors = [e for s in SPLITS for e in scans[s]["errors"]]
    pct = {f"p{q}": round(percentile(areas, q), 4) for q in (10, 50, 90)}
    name = args.name or dataset.name

    stats = {
        "dataset": name,
        "source_url": args.source_url,
        "license": args.license,
        "classes": names,
        "splits": {s: {"images": scans[s]["images"], "instances": scans[s]["instances"]} for s in SPLITS},
        "instances_per_class": {n: sum(scans[s]["per_class"][n] for s in SPLITS) for n in names},
        "bbox_area_pct": pct,
        "label_errors": len(errors),
        # extra keys (allowed by §4.5's required set)
        "total_images": sum(scans[s]["images"] for s in SPLITS),
        "total_instances": len(areas),
        "instances_per_class_per_split": {s: scans[s]["per_class"] for s in SPLITS},
        "bbox_area_pct_note": "box w*h as % of the image; images are letterboxed to 640x640",
        "label_error_files": errors,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    write_tree(dataset, args.out / "tree.txt", args.tree_files)
    if not args.no_plots and areas:
        plot_class_distribution(scans, names, f"{name}: instances per class and split "
                                f"({len(areas):,} boxes, {stats['total_images']:,} images)",
                                args.out / "class_distribution.png")
        plot_bbox_hist(areas, pct, f"{name}: bounding-box size distribution ({len(areas):,} boxes)",
                       args.out / "bbox_size_hist.png")

    for s in SPLITS:
        print(f"{s:>5}: {scans[s]['images']:>5} images  {scans[s]['instances']:>5} instances")
    print(f"total: {stats['total_images']:>5} images  {len(areas):>5} instances")
    print("per class:", stats["instances_per_class"])
    print("bbox area % of image:", pct)
    print(f"label errors: {len(errors)}")
    for e in errors[:50]:
        print(f"  {e['file']}: {e['error']}")
    plots = "" if args.no_plots else ", class_distribution.png, bbox_size_hist.png"
    print(f"wrote {args.out}/stats.json, tree.txt{plots}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
