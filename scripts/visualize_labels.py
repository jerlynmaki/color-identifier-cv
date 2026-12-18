"""Ground-truth annotation grids for a YOLOv8 export -> results/dataset/samples_*.png.

Step A4 (Dev A). For each split it picks ``grid x grid`` images so that **every class
appears at least once** (when the split has it), draws the ground-truth boxes with the
class name on each box, and writes ``samples_<split>.png`` (ai/CLAUDE.md §4.6).

Selection (deterministic for a given ``--seed``):

1. classes are visited rarest-first; for each class not yet shown, take a random image
   that contains it, preferring images with at most ``--max-boxes`` boxes (readable cells);
2. the remaining cells are filled with random images, again preferring few boxes;
3. in ``train`` at most one Roboflow output per source image is used, so the grid does not
   show the same photo twice (Roboflow names files ``<source>_jpg.rf.<hash>.jpg``).

Box colors are the 8 validated categorical slots, in class-id order. Eight hues on a photo
cannot be told apart by color alone, so every box also carries its class name, and each grid
has a legend strip.

``--aug-pair`` also writes ``samples_train_aug_pair.png``: the two augmented train outputs
Roboflow made from one source image, side by side. Roboflow's train export holds only the
augmented outputs, not the un-augmented source, so this pair is what the export can show.

CPU only, needs opencv-python, numpy and pyyaml::

    python scripts/visualize_labels.py --dataset datasets/colorid-objects-v1 \
        --split train valid test --grid 3 --seed 0 --out results/dataset --aug-pair
"""
from __future__ import annotations

import argparse
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

try:
    import cv2
    import numpy as np
    import yaml
except ImportError:  # pragma: no cover
    sys.exit("opencv-python, numpy and pyyaml are needed: pip install -r requirements-final.txt")

SPLITS = ("train", "valid", "test")
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# Validated categorical slots 1-8 (dataviz reference palette, light mode), as hex.
CLASS_HEX = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
DARK_TEXT_SLOTS = {3}  # yellow: dark label text, white elsewhere
TEXT, TEXT_2, SURFACE = (25, 25, 25), (102, 102, 102), (255, 255, 255)  # BGR
FONT = cv2.FONT_HERSHEY_SIMPLEX
CELL = 640          # cell size in px (the export is letterboxed to 640x640)
GAP = 12            # white gap between cells
CAPTION_H = 40      # caption row under each cell
RF_SOURCE = re.compile(r"^(?P<src>.+?)_(?:jpe?g|png)\.rf\.[0-9a-f]+$", re.IGNORECASE)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=Path("datasets/colorid-objects-v1"),
                    help="YOLOv8 export folder holding data.yaml and train/ valid/ test/")
    ap.add_argument("--split", nargs="+", choices=SPLITS, default=list(SPLITS), help="splits to draw")
    ap.add_argument("--grid", type=int, default=3, help="grid side: grid x grid images per split")
    ap.add_argument("--seed", type=int, default=0, help="random seed for the image choice")
    ap.add_argument("--max-boxes", type=int, default=4,
                    help="prefer images with at most this many boxes (readability)")
    ap.add_argument("--out", type=Path, default=Path("results/dataset"), help="output folder")
    ap.add_argument("--aug-pair", action="store_true",
                    help="also write samples_train_aug_pair.png (two augmented outputs of one source)")
    return ap.parse_args(argv)


def hex_to_bgr(h: str) -> tuple[int, int, int]:
    """'#RRGGBB' -> (B, G, R)."""
    h = h.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


def read_names(dataset: Path) -> list[str]:
    """Class names, in id order, from ``<dataset>/data.yaml``."""
    cfg = yaml.safe_load((dataset / "data.yaml").read_text(encoding="utf-8")) or {}
    names = cfg.get("names")
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=int)]
    if not isinstance(names, list) or not names:
        sys.exit(f"{dataset / 'data.yaml'}: no class names")
    if len(names) > len(CLASS_HEX):
        sys.exit(f"{len(names)} classes but only {len(CLASS_HEX)} validated colors; fold or facet first")
    return [str(n) for n in names]


def source_of(stem: str) -> str:
    """Roboflow source-image key of an exported file stem (the stem itself if not a Roboflow name)."""
    m = RF_SOURCE.match(stem)
    return m.group("src") if m else stem


def read_boxes(label: Path) -> list[tuple[int, float, float, float, float]]:
    """YOLO label file -> [(cls, xc, yc, w, h)], skipping malformed lines (A3 counts those)."""
    boxes = []
    for line in label.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        try:
            boxes.append((int(float(parts[0])), *(float(p) for p in parts[1:])))
        except ValueError:
            continue
    return boxes


def load_split(dataset: Path, split: str) -> list[dict]:
    """Every labelled image of a split as {path, stem, source, boxes, classes}."""
    img_dir, lbl_dir = dataset / split / "images", dataset / split / "labels"
    if not img_dir.is_dir() or not lbl_dir.is_dir():
        sys.exit(f"missing {img_dir} or {lbl_dir}: is this a YOLOv8 export?")
    items = []
    for img in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT):
        lbl = lbl_dir / f"{img.stem}.txt"
        boxes = read_boxes(lbl) if lbl.is_file() else []
        if boxes:
            items.append({"path": img, "stem": img.stem, "source": source_of(img.stem),
                          "boxes": boxes, "classes": {b[0] for b in boxes}})
    return items


def choose(items: list[dict], n: int, nc: int, max_boxes: int, rng: random.Random) -> list[dict]:
    """Pick n images covering every class present (rarest first), one per source image."""
    pool = items[:]
    rng.shuffle(pool)
    pool.sort(key=lambda it: len(it["boxes"]) > max_boxes)  # stable: few-box images first
    freq = Counter(c for it in items for c in it["classes"])
    chosen: list[dict] = []
    used_sources: set[str] = set()

    def take(it: dict) -> None:
        chosen.append(it)
        used_sources.add(it["source"])

    for cls in sorted((c for c in range(nc) if freq[c]), key=lambda c: freq[c]):
        if len(chosen) >= n or any(cls in it["classes"] for it in chosen):
            continue
        for it in pool:
            if cls in it["classes"] and it["source"] not in used_sources:
                take(it)
                break
    for it in pool:
        if len(chosen) >= n:
            break
        if it["source"] not in used_sources:
            take(it)
    return chosen


def label_box(img: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int], dark: bool) -> None:
    """Filled name tag at (x, y) = box top-left; drawn inside the box if there is no room above."""
    scale, thick = 0.85, 2
    (tw, th), base = cv2.getTextSize(text, FONT, scale, thick)
    h = th + base + 8
    x = max(0, min(x, img.shape[1] - tw - 10))
    top = y - h if y - h >= 0 else y
    cv2.rectangle(img, (x, top), (x + tw + 10, top + h), color, -1)
    cv2.putText(img, text, (x + 5, top + th + 4), FONT, scale, TEXT if dark else SURFACE, thick, cv2.LINE_AA)


def draw(item: dict, names: list[str]) -> np.ndarray:
    """Image resized to CELL x CELL with its ground-truth boxes and class-name tags."""
    img = cv2.imread(str(item["path"]))
    if img is None:
        sys.exit(f"cannot read {item['path']}")
    img = cv2.resize(img, (CELL, CELL), interpolation=cv2.INTER_AREA)
    boxes = sorted(item["boxes"], key=lambda b: -b[3] * b[4])  # big first, small tags stay on top
    for cls, xc, yc, w, h in boxes:
        color = hex_to_bgr(CLASS_HEX[cls])
        x1, y1 = int((xc - w / 2) * CELL), int((yc - h / 2) * CELL)
        x2, y2 = int((xc + w / 2) * CELL), int((yc + h / 2) * CELL)
        cv2.rectangle(img, (x1, y1), (x2, y2), SURFACE, 5, cv2.LINE_AA)  # ring keeps the box visible
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3, cv2.LINE_AA)
    for cls, xc, yc, w, h in boxes:
        x1, y1 = int((xc - w / 2) * CELL), int((yc - h / 2) * CELL)
        label_box(img, names[cls], max(x1, 0), max(y1, 0), hex_to_bgr(CLASS_HEX[cls]), cls in DARK_TEXT_SLOTS)
    return img


def put(canvas: np.ndarray, text: str, x: int, y: int, scale: float, color: tuple[int, int, int],
        thick: int = 2) -> int:
    """Draw text with its baseline at y; return the x after it."""
    cv2.putText(canvas, text, (x, y), FONT, scale, color, thick, cv2.LINE_AA)
    return x + cv2.getTextSize(text, FONT, scale, thick)[0][0]


def compose(cells: list[np.ndarray], captions: list[str], cols: int, title: str, subtitle: str,
            names: list[str], shown: set[int], legend_all: bool = True) -> np.ndarray:
    """Cells on a white canvas with a title, per-cell captions and a class legend strip.

    ``legend_all=False`` lists only the classes shown (for narrow canvases).
    """
    rows = -(-len(cells) // cols)
    head, legend_h = 110, 70
    width = cols * CELL + (cols + 1) * GAP
    height = head + rows * (CELL + CAPTION_H + GAP) + legend_h
    canvas = np.full((height, width, 3), 255, np.uint8)
    put(canvas, title, GAP, 50, 1.3, TEXT, 3)
    put(canvas, subtitle, GAP, 92, 0.8, TEXT_2)
    for i, (cell, cap) in enumerate(zip(cells, captions, strict=True)):
        r, c = divmod(i, cols)
        x = GAP + c * (CELL + GAP)
        y = head + r * (CELL + CAPTION_H + GAP)
        canvas[y:y + CELL, x:x + CELL] = cell
        put(canvas, cap, x, y + CELL + 28, 0.7, TEXT_2)
    y = height - legend_h // 2 + 10
    x = put(canvas, "Classes:", GAP, y, 0.8, TEXT)
    for cls, name in enumerate(names):
        if not legend_all and cls not in shown:
            continue
        x += 22
        cv2.rectangle(canvas, (x, y - 20), (x + 24, y + 4), hex_to_bgr(CLASS_HEX[cls]), -1)
        x = put(canvas, f"{cls} {name}" + ("" if cls in shown else " (not shown)"), x + 32, y, 0.75, TEXT)
    return canvas


def caption(item: dict, names: list[str]) -> str:
    """Short per-cell caption: source id and the class counts in the image."""
    counts = Counter(names[b[0]] for b in item["boxes"])
    parts = ", ".join(f"{k} x{v}" if v > 1 else k for k, v in sorted(counts.items()))
    return f"{item['source'][:22]}  |  {parts}"


def aug_pair(items: list[dict], names: list[str], rng: random.Random, max_boxes: int) -> tuple | None:
    """Two train outputs of the same source image, preferring few boxes; None if there is no pair."""
    by_src: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        by_src[it["source"]].append(it)
    pairs = [v[:2] for v in by_src.values() if len(v) >= 2]
    if not pairs:
        return None
    rng.shuffle(pairs)
    pairs.sort(key=lambda p: len(p[0]["boxes"]) > max_boxes)
    return pairs[0]


def main(argv: list[str] | None = None) -> int:
    """Write one grid per requested split (and the optional augmentation pair)."""
    args = parse_args(argv)
    if not (args.dataset / "data.yaml").is_file():
        sys.exit(f"{args.dataset / 'data.yaml'} not found. Download/unzip the export first (see notebook 01).")
    names = read_names(args.dataset)
    args.out.mkdir(parents=True, exist_ok=True)
    n = args.grid * args.grid
    status = 0
    for split in args.split:
        items = load_split(args.dataset, split)
        rng = random.Random(f"{args.seed}-{split}")
        chosen = choose(items, n, len(names), args.max_boxes, rng)
        present = {c for it in items for c in it["classes"]}
        shown = {c for it in chosen for c in it["classes"]}
        missing = sorted(present - shown)
        title = f"{args.dataset.name} - {split} split: ground-truth boxes ({len(chosen)} of {len(items):,} images)"
        sub = (f"Random sample, seed {args.seed}, chosen so every class appears at least once; "
               f"letterboxed 640x640" + (", train images are augmented outputs" if split == "train" else ""))
        grid = compose([draw(it, names) for it in chosen], [caption(it, names) for it in chosen],
                       args.grid, title, sub, names, shown)
        out = args.out / f"samples_{split}.png"
        cv2.imwrite(str(out), grid)
        print(f"{split:>5}: {len(chosen)} images, classes shown {len(shown)}/{len(names)} -> {out}")
        for it in chosen:
            print(f"        {it['path'].name}: {len(it['boxes'])} boxes")
        if missing:
            print(f"  WARN: classes in the split but not in the grid: {[names[c] for c in missing]}")
            status = 1
        if split == "train" and args.aug_pair:
            pair = aug_pair(items, names, random.Random(f"{args.seed}-pair"), args.max_boxes)
            if pair is None:
                print("  no source image with two train outputs: skipping the augmentation pair")
                continue
            img = compose([draw(it, names) for it in pair],
                          [f"output {i + 1}: {it['path'].name[-24:]}" for i, it in enumerate(pair)], 2,
                          "Roboflow x2 augmentation: one source, 2 outputs",
                          f"source {pair[0]['source']}; each output has its own random draw",
                          names, {c for it in pair for c in it["classes"]}, legend_all=False)
            pout = args.out / "samples_train_aug_pair.png"
            cv2.imwrite(str(pout), img)
            print(f"        augmentation pair -> {pout}")
    return status


if __name__ == "__main__":
    sys.exit(main())
