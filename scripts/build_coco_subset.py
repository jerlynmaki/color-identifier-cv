"""Fallback dataset builder: COCO-2017 subset -> YOLOv8 (YOLOv5-format) export.

Pulls a class-balanced subset of COCO 2017 through the FiftyOne dataset zoo, keeps
only the requested classes, drops boxes smaller than ``--min-box-area`` of the image
(and any image left with no boxes), and exports YOLO txt labels plus a data.yaml.
The export is then uploaded to Roboflow as project ``colorid-objects`` (Step A2),
where preprocessing, augmentation and the 70/20/10 split are applied.

COCO annotations: CC BY 4.0. Images: Flickr terms of use. Credit: "COCO 2017,
cocodataset.org" (Lin et al., 2014).

Run in Colab (needs network and ~1 GB disk for the annotation files):

    pip install fiftyone
    python scripts/build_coco_subset.py \
        --classes bottle cup book "cell phone" backpack handbag umbrella "teddy bear" \
        --max-samples 1500 --out datasets/coco-subset-raw
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

DEFAULT_CLASSES = ["bottle", "cup", "book", "cell phone", "backpack", "handbag", "umbrella", "teddy bear"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES,
                    help="COCO class names to keep, in the order that becomes the class ids")
    ap.add_argument("--max-samples", type=int, default=1500,
                    help="target total number of images (split evenly across classes before dedup)")
    ap.add_argument("--split", default="train", choices=["train", "validation"],
                    help="COCO 2017 split to sample from")
    ap.add_argument("--min-box-area", type=float, default=0.005,
                    help="drop boxes whose area is below this fraction of the image (0.005 = 0.5%%)")
    ap.add_argument("--seed", type=int, default=0, help="shuffle seed for reproducible sampling")
    ap.add_argument("--out", type=Path, default=Path("datasets/coco-subset-raw"),
                    help="output folder (YOLO images/ + labels/ + data.yaml + build_summary.json)")
    return ap.parse_args(argv)


def build(classes: list[str], max_samples: int, split: str, min_box_area: float,
          seed: int, out: Path) -> dict:
    """Build and export the subset. Returns a summary dict (also written to the output folder)."""
    try:
        import fiftyone as fo
        import fiftyone.zoo as foz
        from fiftyone import ViewField as F
    except ImportError:
        sys.exit("fiftyone is not installed: run `pip install fiftyone` (Colab) and retry.")

    per_class = max(1, max_samples // len(classes))
    name = f"colorid-coco-{split}-{seed}"
    if fo.dataset_exists(name):
        fo.delete_dataset(name)
    merged = fo.Dataset(name)
    for cls in classes:  # per-class quota keeps rare classes (teddy bear, umbrella) represented
        part = foz.load_zoo_dataset(
            "coco-2017", split=split, label_types=["detections"], classes=[cls],
            only_matching=True, max_samples=per_class, shuffle=True, seed=seed,
            dataset_name=f"{name}-{cls.replace(' ', '_')}",
        )
        merged.merge_samples(part)  # keyed by filepath: duplicates across classes merge
        part.delete()

    area = F("bounding_box")[2] * F("bounding_box")[3]  # relative w * h
    view = merged.filter_labels("ground_truth", F("label").is_in(classes) & (area >= min_box_area))
    view = view.match(F("ground_truth.detections").length() > 0)

    out.mkdir(parents=True, exist_ok=True)
    view.export(export_dir=str(out), dataset_type=fo.types.YOLOv5Dataset,
                label_field="ground_truth", classes=classes, split="train")

    inst = Counter(d.label for s in view.select_fields("ground_truth")
                   for d in s.ground_truth.detections)
    summary = {
        "source": "COCO 2017 (cocodataset.org), via FiftyOne zoo",
        "coco_split": split,
        "classes": classes,
        "images": len(view),
        "instances": sum(inst.values()),
        "instances_per_class": {c: inst.get(c, 0) for c in classes},
        "min_box_area": min_box_area,
        "seed": seed,
    }
    (out / "build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    a = parse_args(argv)
    summary = build(a.classes, a.max_samples, a.split, a.min_box_area, a.seed, a.out)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
