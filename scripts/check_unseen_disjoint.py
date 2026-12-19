"""Check that the unseen test media never appears in the training dataset (Step C4).

Rubric Instr #7 asks for test images or videos that the group captured and that are
separate from the training data. This script checks that claim in two parts:

1. **Disjointness.** Every unseen image (under ``--unseen``, recursively, which covers
   ``images/`` and ``regression/``) and frames sampled from every unseen video
   (one per ``--video-step`` seconds) get a 64-bit perceptual hash (``imagehash.phash``).
   The left-right mirror of each one is hashed too, because Roboflow's training copies
   may be flipped. Each hash is compared with the hash of every image in
   ``--dataset/{train,valid,test}/images``. A Hamming distance ``<= --threshold``
   (default 5) counts as a near-duplicate and the check **fails**.
2. **Manifest.** ``manifest.csv`` (schema: ai/CLAUDE.md §4.5) is checked against the
   files on disk and the frozen class list. Schema errors **fail**. Coverage targets
   (at least 30 images, at least 2 videos, each class at least 3 times, the lighting
   spread, the midterm failure objects, negatives and multi-object scenes) give
   **WARN** lines, or failures with ``--strict``.

The report is printed and written to ``--out`` (default ``results/unseen/disjoint_check.txt``).
Exit code 0 = PASS, 1 = FAIL, 2 = setup error (dataset or unseen media missing).

Manifest conventions (see ``test_media/unseen/README.md``):

* ``file`` is the repo-relative POSIX path, the same string ``inference.py`` writes to
  ``predictions.csv`` (e.g. ``test_media/unseen/images/IMG_0001.jpg``).
* One row per **ground-truth object**: a scene with 3 objects has 3 rows with the same
  ``file``. A negative scene (no target class) has one row with
  ``expected_class=none`` and ``expected_color_family=none``.
* An **out-of-distribution object** (a real object outside the 8 classes, e.g. a stand-in
  for a midterm failure object) has ``expected_class=none`` but a real
  ``expected_color_family``: the detector is expected to miss it, and its color is
  scored in the C2 regression set. Its note starts with
  ``out-of-distribution class – expected miss``.
* ``is_midterm_failure_case`` is ``yes`` or ``no``.

Usage::

    python scripts/check_unseen_disjoint.py --unseen test_media/unseen --dataset datasets/colorid-objects-v1
    python scripts/check_unseen_disjoint.py --threshold 8 --strict
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
SPLITS = ("train", "valid", "test")
MANIFEST_HEADER = ["file", "media_type", "lighting", "expected_class", "expected_color_family",
                   "is_midterm_failure_case", "notes"]
LIGHTING = {"daylight", "warm_indoor", "dim", "mixed"}
MEDIA_TYPES = {"image", "video"}
YES_NO = {"yes", "no"}
NONE = "none"
# Fallback class list if the dataset's data.yaml cannot be read (frozen in data/DATASET_CARD.md).
DEFAULT_CLASSES = ["bottle", "cup", "book", "cell phone", "backpack", "handbag", "umbrella", "teddy bear"]
# C4 coverage targets (ai/CLAUDE.md §5, Step C4).
MIN_IMAGES = 30
MIN_VIDEOS = 2
MIN_PER_CLASS = 3
MIN_FAILURE_OBJECTS = 4  # orange vitamin box, dark blue item, navy logo shirt, glass bottle


# ----------------------------------------------------------------------------- hashing
def phash_bits(img: Image.Image) -> np.ndarray:
    """Return the 64-bit perceptual hash of ``img`` as a flat bool array."""
    import imagehash

    return np.asarray(imagehash.phash(img).hash, dtype=bool).ravel()


def load_image(path: Path) -> Image.Image:
    """Open an image upright (phone EXIF rotation applied) in RGB."""
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def hash_variants(img: Image.Image) -> list[np.ndarray]:
    """Hashes of the image and its left-right mirror."""
    from PIL import ImageOps

    return [phash_bits(img), phash_bits(ImageOps.mirror(img))]


def video_frames(path: Path, step_sec: float) -> list[tuple[int, Image.Image]]:
    """Sample one frame every ``step_sec`` seconds (always including frame 0)."""
    import cv2
    from PIL import Image

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(fps * step_sec))
    out: list[tuple[int, Image.Image]] = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            out.append((idx, Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))))
        idx += 1
    cap.release()
    return out


def hamming_min(query: np.ndarray, bank: np.ndarray) -> tuple[int, int]:
    """Smallest Hamming distance from one hash to a (N, 64) bool bank, and its index."""
    d = np.count_nonzero(bank != query, axis=1)
    i = int(np.argmin(d))
    return int(d[i]), i


# ----------------------------------------------------------------------------- inputs
def rel(p: Path) -> str:
    """Repo-relative POSIX path when possible (matches inference.py's ``file`` column)."""
    try:
        return p.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def read_classes(dataset: Path) -> list[str]:
    """Class names from the dataset's data.yaml, or the frozen default list."""
    yml = dataset / "data.yaml"
    if yml.is_file():
        try:
            import yaml

            names = yaml.safe_load(yml.read_text(encoding="utf-8")).get("names")
            if isinstance(names, dict):
                names = [names[k] for k in sorted(names)]
            if names:
                return [str(n) for n in names]
        except Exception as exc:  # noqa: BLE001  (fall back, but say so)
            print(f"[disjoint] could not read {yml}: {exc}; using the frozen class list", file=sys.stderr)
    return list(DEFAULT_CLASSES)


def read_families() -> list[str]:
    """The 13 midterm color families (from colorid), plus Unknown."""
    try:
        from colorid import FAMILIES

        return list(FAMILIES)
    except Exception:  # noqa: BLE001
        return []


def unseen_media(unseen: Path) -> tuple[list[Path], list[Path]]:
    """All image and video files under ``unseen`` (recursive), sorted."""
    files = sorted(p for p in unseen.rglob("*") if p.is_file())
    return ([p for p in files if p.suffix.lower() in IMAGE_EXTS],
            [p for p in files if p.suffix.lower() in VIDEO_EXTS])


def dataset_images(dataset: Path) -> list[Path]:
    """All images in ``dataset/{train,valid,test}/images``."""
    out: list[Path] = []
    for s in SPLITS:
        d = dataset / s / "images"
        if d.is_dir():
            out += sorted(p for p in d.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    return out


# ----------------------------------------------------------------------------- report
@dataclass
class Report:
    """Collects report lines and the overall verdict."""

    lines: list[str] = field(default_factory=list)
    fails: int = 0
    warns: int = 0

    def add(self, text: str = "") -> None:
        self.lines.append(text)

    def fail(self, text: str) -> None:
        self.fails += 1
        self.lines.append(f"FAIL  {text}")

    def warn(self, text: str) -> None:
        self.warns += 1
        self.lines.append(f"WARN  {text}")

    def ok(self, text: str) -> None:
        self.lines.append(f"OK    {text}")


def check_disjoint(rep: Report, dataset: Path, images: list[Path], videos: list[Path],
                   threshold: int, step_sec: float) -> None:
    """Hash everything and report each unseen item's nearest training image."""
    train = dataset_images(dataset)
    rep.add(f"Training images hashed: {len(train)} ({dataset.as_posix()}/{{{','.join(SPLITS)}}}/images)")
    bank = np.stack([phash_bits(load_image(p)) for p in train])

    queries: list[tuple[str, list[np.ndarray]]] = []
    for p in images:
        queries.append((rel(p), hash_variants(load_image(p))))
    for v in videos:
        frames = video_frames(v, step_sec)
        if not frames:
            rep.fail(f"{rel(v)}: no frames could be read")
        for idx, im in frames:
            queries.append((f"{rel(v)}#frame{idx}", hash_variants(im)))
    rep.add(f"Unseen items hashed: {len(images)} images + {len(queries) - len(images)} video frames "
            f"from {len(videos)} videos (1 frame / {step_sec:g} s), each also mirrored")
    rep.add(f"Near-duplicate rule: Hamming distance <= {threshold} of 64 bits")
    rep.add("")
    rep.add(f"{'distance':>8}  {'unseen item':<60}  nearest training image")

    dists: list[int] = []
    dupes = 0
    for name, hashes in queries:
        d, i = min(hamming_min(h, bank) for h in hashes)
        dists.append(d)
        flag = "  <-- DUPLICATE" if d <= threshold else ""
        dupes += d <= threshold
        rep.add(f"{d:>8}  {name:<60}  {rel(train[i])}{flag}")
    rep.add("")
    if dupes:
        rep.fail(f"{dupes} unseen item(s) within distance {threshold} of a training image")
    else:
        rep.ok(f"0 of {len(queries)} unseen items within distance {threshold}; "
               f"closest distance {min(dists)}, median {int(np.median(dists))}")


def check_manifest(rep: Report, manifest: Path, images: list[Path], videos: list[Path],
                   classes: list[str], families: list[str], strict: bool) -> None:
    """Validate the manifest schema and report coverage against the C4 targets."""
    gap = rep.fail if strict else rep.warn
    if not manifest.is_file():
        rep.fail(f"{rel(manifest)} not found")
        return
    with manifest.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        header = reader.fieldnames or []
        rows = list(reader)
    if header != MANIFEST_HEADER:
        rep.fail(f"manifest header {header} != {MANIFEST_HEADER}")
        return

    on_disk = {rel(p): "image" for p in images} | {rel(p): "video" for p in videos}
    fam_ok = set(families) | {NONE}
    n_err = 0
    for n, r in enumerate(rows, start=2):
        errs = [f"'{c}' empty" for c in MANIFEST_HEADER[:-1] if not (r.get(c) or "").strip()]
        f, mt = r["file"].strip(), r["media_type"].strip()
        if f and f not in on_disk:
            errs.append(f"file '{f}' not found under the unseen folder (use the repo-relative path)")
        elif f and mt and on_disk[f] != mt:
            errs.append(f"media_type '{mt}' but the file is a {on_disk[f]}")
        if mt and mt not in MEDIA_TYPES:
            errs.append(f"media_type '{mt}' not in {sorted(MEDIA_TYPES)}")
        if r["lighting"] and r["lighting"] not in LIGHTING:
            errs.append(f"lighting '{r['lighting']}' not in {sorted(LIGHTING)}")
        if r["expected_class"] and r["expected_class"] not in set(classes) | {NONE}:
            errs.append(f"expected_class '{r['expected_class']}' not in {classes} or '{NONE}'")
        if families and r["expected_color_family"] and r["expected_color_family"] not in fam_ok:
            errs.append(f"expected_color_family '{r['expected_color_family']}' not in {sorted(fam_ok)}")
        if r["expected_class"] != NONE and r["expected_color_family"] == NONE:
            errs.append(f"expected_color_family is '{NONE}' but expected_class is '{r['expected_class']}'")
        if r["is_midterm_failure_case"] and r["is_midterm_failure_case"] not in YES_NO:
            errs.append(f"is_midterm_failure_case '{r['is_midterm_failure_case']}' not in {sorted(YES_NO)}")
        for e in errs:
            rep.fail(f"manifest line {n}: {e}")
        n_err += len(errs)
    if not n_err:
        rep.ok(f"manifest schema: {len(rows)} rows, every required column filled and valid")

    listed = {r["file"].strip() for r in rows}
    for f in sorted(set(on_disk) - listed):
        gap(f"{f} is on disk but not in the manifest")

    # Coverage (C4 targets); only files that exist count.
    rows = [r for r in rows if r["file"].strip() in on_disk]
    files = {r["file"].strip(): r["media_type"].strip() for r in rows}
    n_img = sum(t == "image" for t in files.values())
    n_vid = sum(t == "video" for t in files.values())
    per_file = Counter(r["file"].strip() for r in rows if r["expected_class"] != NONE)
    per_class = Counter(r["expected_class"] for r in rows if r["expected_class"] != NONE)
    lighting = Counter(r["lighting"] for r in {r["file"].strip(): r for r in rows}.values())
    failures = {r["file"].strip() for r in rows if r["is_midterm_failure_case"] == "yes"}
    negatives = {r["file"].strip() for r in rows
                 if r["expected_class"] == NONE and r["expected_color_family"] == NONE}
    ood = {r["file"].strip() for r in rows
           if r["expected_class"] == NONE and r["expected_color_family"] != NONE}
    multi = [f for f, c in per_file.items() if c > 1]

    rep.add("")
    rep.add(f"Coverage: {n_img} images, {n_vid} videos, {sum(per_class.values())} ground-truth objects")
    (rep.ok if n_img >= MIN_IMAGES else gap)(f"images: {n_img} (target >= {MIN_IMAGES})")
    (rep.ok if n_vid >= MIN_VIDEOS else gap)(f"videos: {n_vid} (target >= {MIN_VIDEOS})")
    for c in classes:
        (rep.ok if per_class[c] >= MIN_PER_CLASS else gap)(f"class '{c}': {per_class[c]} objects "
                                                          f"(target >= {MIN_PER_CLASS})")
    for li in ("daylight", "warm_indoor", "dim"):
        (rep.ok if lighting[li] else gap)(f"lighting '{li}': {lighting[li]} files")
    if lighting["mixed"]:
        rep.ok(f"lighting 'mixed': {lighting['mixed']} files")
    (rep.ok if len(failures) >= MIN_FAILURE_OBJECTS else gap)(
        f"midterm failure-case files: {len(failures)} (target >= {MIN_FAILURE_OBJECTS}: vitamin box, "
        "dark blue item, navy logo shirt, glass bottle)")
    (rep.ok if negatives else gap)(f"negative scenes (expected_class={NONE}): {len(negatives)}")
    (rep.ok if multi else gap)(f"multi-object scenes: {len(multi)}")
    if ood:
        rep.ok(f"out-of-distribution objects (expected miss, color scored in C2): {len(ood)} "
               f"({', '.join(sorted(Path(f).name for f in ood))})")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns the process exit code."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="Exit code: 0 PASS, 1 FAIL, 2 setup error.")
    ap.add_argument("--unseen", default="test_media/unseen",
                    help="unseen media folder, searched recursively (default: %(default)s)")
    ap.add_argument("--dataset", default="datasets/colorid-objects-v1",
                    help="YOLOv8 dataset with {train,valid,test}/images (default: %(default)s)")
    ap.add_argument("--manifest", default=None,
                    help="ground-truth manifest (default: <unseen>/manifest.csv)")
    ap.add_argument("--threshold", type=int, default=5,
                    help="max Hamming distance (of 64) that counts as a duplicate (default: %(default)s)")
    ap.add_argument("--video-step", type=float, default=1.0,
                    help="seconds between sampled video frames (default: %(default)s)")
    ap.add_argument("--out", default="results/unseen/disjoint_check.txt",
                    help="report file (default: %(default)s)")
    ap.add_argument("--strict", action="store_true",
                    help="treat coverage gaps (counts, lighting, classes) as failures, not warnings")
    args = ap.parse_args(argv)

    unseen, dataset = Path(args.unseen), Path(args.dataset)
    manifest = Path(args.manifest) if args.manifest else unseen / "manifest.csv"
    if not unseen.is_dir():
        print(f"[disjoint] unseen folder not found: {unseen}", file=sys.stderr)
        return 2
    if not dataset_images(dataset):
        print(f"[disjoint] no training images in {dataset}/{{train,valid,test}}/images. Unzip the A2 export "
              "(Drive link in docs/handoff/A.md) or run scripts/download_dataset.py, then "
              "scripts/fix_data_yaml.py", file=sys.stderr)
        return 2
    images, videos = unseen_media(unseen)
    if not images and not videos:
        print(f"[disjoint] no images or videos under {unseen}", file=sys.stderr)
        return 2

    rep = Report()
    rep.add("Unseen-vs-training disjointness check (scripts/check_unseen_disjoint.py, Step C4)")
    rep.add(f"Command: python scripts/check_unseen_disjoint.py {' '.join(sys.argv[1:] if argv is None else argv)}")
    rep.add("")
    check_disjoint(rep, dataset, images, videos, args.threshold, args.video_step)
    check_manifest(rep, manifest, images, videos, read_classes(dataset), read_families(), args.strict)
    rep.add("")
    verdict = "FAIL" if rep.fails else "PASS"
    rep.add(f"RESULT: {verdict} ({rep.fails} fail, {rep.warns} warn)")

    text = "\n".join(rep.lines) + "\n"
    print(text, end="")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return 1 if rep.fails else 0


if __name__ == "__main__":
    sys.exit(main())
