"""Normalize a YOLOv8 export's data.yaml (runtime copy) and write the portable data/data.yaml.

Roboflow exports ``data.yaml`` with relative ``../train/images`` paths and with class
names **sorted alphabetically**, which would change the class ids frozen in A1
(``data/DATASET_CARD.md``: 0 bottle, 1 cup, 2 book, 3 cell phone, 4 backpack,
5 handbag, 6 umbrella, 7 teddy bear). This script:

1. checks the ``train/ valid/ test/`` × ``images/ labels/`` layout;
2. if the export's class order differs from ``--classes``, rewrites the class id in
   every label file so the frozen ids hold (exact same set of names required);
3. writes the **runtime** ``<dataset>/data.yaml`` with an absolute ``path:``
   (ai/CLAUDE.md §4.1), and
4. writes the **committed** ``data/data.yaml``: identical, but ``path: .``.

It is idempotent: once the yaml lists the frozen order, a second run changes no labels.
Run it again whenever the dataset is unzipped somewhere new (each Colab session).

    python scripts/fix_data_yaml.py --dataset datasets/colorid-objects-v1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover
    sys.exit("pyyaml is not installed: pip install -r requirements-final.txt")

FROZEN_CLASSES = ["bottle", "cup", "book", "cell phone", "backpack", "handbag", "umbrella", "teddy bear"]
SPLITS = {"train": "train/images", "val": "valid/images", "test": "test/images"}
HEADER = ("# colorid-objects v1: COCO 2017 subset (annotations CC BY 4.0, images Flickr terms of use).\n"
          "# Written by scripts/fix_data_yaml.py. Class ids are frozen (data/DATASET_CARD.md).\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=Path("datasets/colorid-objects-v1"),
                    help="export folder holding data.yaml and train/ valid/ test/")
    ap.add_argument("--committed-out", default="data/data.yaml",
                    help="where the portable copy (path: .) is written; '' to skip")
    ap.add_argument("--classes", nargs="+", default=FROZEN_CLASSES, help="frozen class order (index = class id)")
    ap.add_argument("--keep-export-order", action="store_true",
                    help="trust the export's class order instead of remapping to --classes")
    return ap.parse_args(argv)


def _canon(name: str) -> str:
    """Compare names loosely: Roboflow may write 'cell-phone' or 'Cell_Phone'."""
    return name.strip().lower().replace("-", " ").replace("_", " ")


def read_names(cfg: dict) -> list[str]:
    """Class names from a data.yaml dict (list or {id: name} form)."""
    names = cfg.get("names")
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=int)]
    if not isinstance(names, list) or not names:
        sys.exit("data.yaml has no 'names' list")
    return [str(n) for n in names]


def build_remap(export_names: list[str], frozen: list[str]) -> dict[int, int]:
    """Map export class id -> frozen class id. Exits if the class sets differ."""
    index = {_canon(n): i for i, n in enumerate(frozen)}
    missing = [n for n in export_names if _canon(n) not in index]
    extra = sorted(set(index) - {_canon(n) for n in export_names})
    if missing or extra:
        sys.exit(f"class sets differ. In export only: {missing}; in frozen list only: {extra}. "
                 "Fix the classes in Roboflow (Modify Classes) or pass --keep-export-order.")
    return {i: index[_canon(n)] for i, n in enumerate(export_names)}


def remap_labels(root: Path, remap: dict[int, int]) -> tuple[int, int]:
    """Rewrite class ids in every ``*/labels/*.txt``.

    Returns (files whose class ids changed, total boxes). Every file is written back in the
    same normalized form (single spaces, final newline), but only id changes are counted.
    """
    pending: list[tuple[Path, str]] = []
    boxes = id_changed = 0
    for txt in sorted(root.glob("*/labels/*.txt")):
        out_lines = []
        file_ids_changed = False
        for line in txt.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if not parts:
                continue
            cid = int(float(parts[0]))
            if cid not in remap:
                sys.exit(f"{txt}: class id {cid} is outside the export's {len(remap)} names")
            out_lines.append(" ".join([str(remap[cid]), *parts[1:]]))
            boxes += 1
            file_ids_changed = file_ids_changed or remap[cid] != cid
        new = "\n".join(out_lines) + ("\n" if out_lines else "")
        id_changed += file_ids_changed
        if new != txt.read_text(encoding="utf-8"):
            pending.append((txt, new))
    for txt, new in pending:  # read everything first, then write, so a bad file aborts before any change
        txt.write_text(new, encoding="utf-8")
    return id_changed, boxes


def render(path: str, names: list[str]) -> str:
    """data.yaml text in the §4.1 key order."""
    body = {"path": path, **SPLITS, "nc": len(names), "names": names}
    return HEADER + yaml.safe_dump(body, sort_keys=False, allow_unicode=True, default_flow_style=None)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    a = parse_args(argv)
    root = a.dataset.resolve()
    src = root / "data.yaml"
    if not src.is_file():
        sys.exit(f"{src} not found: download or unzip the export first")
    missing = [f"{s}/{d}" for s in ("train", "valid", "test") for d in ("images", "labels")
               if not (root / s / d).is_dir()]
    if missing:
        sys.exit(f"{root} is missing {missing} (expected Roboflow's YOLOv8 layout)")

    export_names = read_names(yaml.safe_load(src.read_text(encoding="utf-8")) or {})
    if a.keep_export_order:
        names = export_names
    else:
        remap = build_remap(export_names, a.classes)
        names = list(a.classes)
        if any(k != v for k, v in remap.items()):
            changed, boxes = remap_labels(root, remap)
            print(f"remapped class ids {export_names} -> {names}: "
                  f"{changed} label files had ids changed, {boxes} boxes in total")
        else:
            print("class order already matches the frozen list; labels unchanged")

    src.write_text(render(root.as_posix(), names), encoding="utf-8")
    print(f"wrote runtime {src} (path: {root.as_posix()})")
    if a.committed_out:
        out = Path(a.committed_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render(".", names), encoding="utf-8")
        print(f"wrote committed {a.committed_out} (path: .)")
    print(f"nc={len(names)} names={names}")


if __name__ == "__main__":
    main()
