"""Check the shared contracts of ai/CLAUDE.md §4 for one stream or all of them.

Each check prints one line ``[PASS|WARN|FAIL] <stream> <item>: <message>``.

* A required artifact that does not exist yet is WARN (not yet due).
* A file that is still a scaffold stub (contains the stub marker, see STUB_MARKER) is WARN.
* An artifact that exists but breaks its schema is FAIL.
* Repo-hygiene breaches (frozen midterm file changed, tracked file over 25 MB,
  tracked ``datasets/``/``runs/``, AI files outside ``ai/``) are FAIL.
* Handoff log (ai/CLAUDE.md §2): each ``docs/handoff/<X>.md`` may hold only well-formed entries sent by
  Dev X, in time order, and may only grow at the bottom compared with ``origin/main`` (skipped if that ref
  is missing). ``docs/HANDOFF.md`` is an index and must hold no entries. Breaches are FAIL.

Exit code is 1 if any FAIL (or any WARN with ``--strict``), else 0.

Usage:
    python scripts/verify_contracts.py --stream all
    python scripts/verify_contracts.py --stream B --strict
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover - pyyaml is in requirements-final.txt
    yaml = None

REPO_ROOT = Path(__file__).resolve().parents[1]
STUB_MARKER = "SCAFFOLD" + "-STUB"  # split so this file is not flagged
MAX_TRACKED_BYTES = 25 * 1024 * 1024

# git blob ids of the frozen midterm baseline (ai/CLAUDE.md §0 rule 5), taken at commit 3d37440.
FROZEN_BLOBS: dict[str, str] = {
    "color.py": "644c1587251a25af0d63f1095b73112a124d9aa1",
    "web.py": "8a6139317720b597f7e3fd1a8b305dc639b133fa",
    "requirements.txt": "3ef9f9faa608f576e0ff15c75a14fa8b1751f7f3",
    "requirements-render.txt": "c26b786ecfa271f4d9d249bcf5436250567a12b6",
    "templates/index.html": "beeb224a979ec93809f1c2a7e534dab9c98ca02d",
}

# ---- §4.5 / §4.6 schemas -------------------------------------------------------
DATA_YAML_KEYS = ["path", "train", "val", "test", "nc", "names"]
STATS_KEYS = ["dataset", "source_url", "license", "classes", "splits",
              "instances_per_class", "bbox_area_pct", "label_errors"]
METRICS_KEYS = ["model", "weights", "split", "epochs", "imgsz", "batch", "device", "precision",
                "recall", "mAP50", "mAP50_95", "per_class", "speed_ms"]
SUMMARY_KEYS = ["weights", "n_images", "n_videos", "n_gt_objects", "det_recall", "false_positives",
                "mean_conf", "color_top1_acc", "color_top2_acc", "midterm_baseline_acc",
                "cpu_ms_per_frame", "device"]
CSV_HEADERS: dict[str, list[str]] = {
    "colorid/palettes/colors.csv": ["name", "family", "r", "g", "b", "hex", "source"],
    "test_media/unseen/manifest.csv": ["file", "media_type", "lighting", "expected_class",
                                       "expected_color_family", "is_midterm_failure_case", "notes"],
    "results/unseen/predictions.csv": ["file", "frame", "det_id", "track_id", "class_name", "conf", "x1",
                                       "y1", "x2", "y2", "dominant_family", "dominant_shade",
                                       "dominant_pct", "dominant_hex", "secondary", "wb"],
    "results/color/regression.csv": ["case", "expected_family", "midterm_family", "midterm_pct",
                                     "v2_family", "v2_pct", "fixed"],
}
LIGHTING = {"daylight", "warm_indoor", "dim", "mixed"}

# ---- handoff log (ai/CLAUDE.md §2) ----------------------------------------------
HANDOFF_INDEX = "docs/HANDOFF.md"
HANDOFF_BASE_REF = "origin/main"
ENTRY_START = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2} \|")
ENTRY = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}) \| from Dev ([ABCD]) → Dev [ABCD][^|]*"
                   r" \| [^|].* \| (open|accepted|done|rejected.*)$")


def handoff_file(stream: str) -> str:
    """Repo-relative path of ``stream``'s own append-only handoff file."""
    return f"docs/handoff/{stream}.md"

STREAM_FILES: dict[str, list[str]] = {
    "A": ["scripts/download_dataset.py", "scripts/fix_data_yaml.py", "scripts/dataset_stats.py",
          "scripts/visualize_labels.py", "notebooks/01_dataset_colab.ipynb", "data/DATASET_CARD.md",
          "data/data.yaml", "docs/sections/01_dataset.md", "docs/video/segment_A_dataset.md"]
         + [f"results/dataset/{f}" for f in ["stats.json", "class_distribution.png", "bbox_size_hist.png",
                                             "samples_train.png", "samples_valid.png", "samples_test.png",
                                             "tree.txt"]],
    "B": ["train.py", "evaluate.py", "scripts/plot_training_curves.py", "scripts/collect_training_artifacts.py",
          "notebooks/02_train_colab.ipynb", "weights/best.pt", "docs/sections/02_training.md",
          "docs/video/segment_B_training.md"]
         + [f"results/training/{f}" for f in ["results.png", "results.csv", "args.yaml", "confusion_matrix.png",
                                              "confusion_matrix_normalized.png", "PR_curve.png", "P_curve.png",
                                              "R_curve.png", "F1_curve.png", "labels.jpg", "val_batch0_labels.jpg",
                                              "val_batch0_pred.jpg", "curves_labeled.png", "train_console.txt"]]
         + [f"results/metrics/{f}" for f in ["metrics_val.json", "metrics_test.json", "val_console.txt",
                                             "test_console.txt"]],
    "C": ["colorid/__init__.py", "colorid/types.py", "colorid/color_pipeline.py", "colorid/white_balance.py",
          "colorid/palette.py", "colorid/smoothing.py", "colorid/palettes/colors.csv", "inference.py",
          "scripts/color_regression.py", "scripts/check_unseen_disjoint.py", "scripts/score_unseen.py",
          "notebooks/03_inference_colab.ipynb", "tests/test_color_pipeline.py", "tests/test_inference_smoke.py",
          "test_media/unseen/manifest.csv", "docs/sections/03_testing.md", "docs/video/segment_C_testing.md",
          "results/color/regression.csv", "results/color/before_after.png", "results/unseen/predictions.csv",
          "results/unseen/summary.json", "results/unseen/failure_gallery.png",
          "results/unseen/confidence_hist.png"],
    "D": ["CLAUDE.md", "ai/CLAUDE.md", "ai/PROMPTS.md", "ai/AI_NOTES.md", "README.md", ".gitignore",
          ".gitattributes", ".githooks/commit-msg", "ruff.toml", "requirements-final.txt",
          ".github/pull_request_template.md", ".github/workflows/ci.yml", ".github/scripts/check_ai_attribution.py",
          "scripts/verify_contracts.py", "tests/test_contracts.py", "tests/test_ai_attribution.py",
          "docs/PROGRESS.md", "docs/HANDOFF.md", "docs/FINAL_DOCUMENTATION.md", "docs/RUBRIC_SELF_CHECK.md",
          "docs/video/STORYBOARD.md", "docs/video/SCRIPT.md"],
}
for _stream, _files in STREAM_FILES.items():
    _files.append(handoff_file(_stream))


@dataclass
class Report:
    """Collects check results."""

    rows: list[tuple[str, str, str, str]] = field(default_factory=list)

    def add(self, level: str, stream: str, item: str, msg: str) -> None:
        self.rows.append((level, stream, item, msg))

    def count(self, level: str) -> int:
        return sum(1 for r in self.rows if r[0] == level)


# ---- individual validators (return a list of problems; empty = OK) -------------
def _is_frac(x: object) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and 0.0 <= float(x) <= 1.0


def validate_data_yaml(path: Path, *, committed: bool = True) -> list[str]:
    """Check data.yaml keys, ``nc == len(names)`` and (committed copy) ``path: .``."""
    if yaml is None:
        return ["pyyaml not installed"]
    try:
        d = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        return [f"invalid YAML: {exc}"]
    errs = [f"missing key '{k}'" for k in DATA_YAML_KEYS if k not in d]
    names = d.get("names")
    if isinstance(names, dict):
        names = list(names.values())
    if "nc" in d and isinstance(names, list) and d["nc"] != len(names):
        errs.append(f"nc={d['nc']} but {len(names)} names")
    if d.get("val") not in (None, "valid/images"):
        errs.append(f"val should be 'valid/images', got {d.get('val')!r}")
    if committed and d.get("path") not in (None, "."):
        errs.append(f"committed data.yaml must have 'path: .', got {d.get('path')!r}")
    return errs


def _load_json(path: Path) -> tuple[dict | None, list[str]]:
    try:
        return json.loads(path.read_text(encoding="utf-8")), []
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        return None, [f"invalid JSON: {exc}"]


def validate_stats(path: Path) -> list[str]:
    """Check results/dataset/stats.json (§4.5)."""
    d, errs = _load_json(path)
    if d is None:
        return errs
    errs = [f"missing key '{k}'" for k in STATS_KEYS if k not in d]
    for split in ("train", "valid", "test"):
        s = d.get("splits", {}).get(split)
        if not isinstance(s, dict) or not {"images", "instances"} <= s.keys():
            errs.append(f"splits.{split} needs images + instances")
    imgs = sum(int(d.get("splits", {}).get(s, {}).get("images", 0) or 0) for s in ("train", "valid", "test"))
    if "splits" in d and not 300 <= imgs <= 5000:
        errs.append(f"total images {imgs} outside 300–5000")
    if not {"p10", "p50", "p90"} <= set(d.get("bbox_area_pct", {})):
        errs.append("bbox_area_pct needs p10, p50, p90")
    return errs


def validate_metrics(path: Path) -> list[str]:
    """Check results/metrics/metrics_{val,test}.json (§4.5)."""
    d, errs = _load_json(path)
    if d is None:
        return errs
    errs = [f"missing key '{k}'" for k in METRICS_KEYS if k not in d]
    for k in ("precision", "recall", "mAP50", "mAP50_95"):
        if k in d and not _is_frac(d[k]):
            errs.append(f"{k} must be a number in [0, 1]")
    if "epochs" in d and isinstance(d["epochs"], int) and not 20 <= d["epochs"] <= 50:
        errs.append(f"epochs={d['epochs']} outside 20–50 (explain in docs)")
    for cls, row in (d.get("per_class") or {}).items():
        if not isinstance(row, dict) or not {"P", "R", "mAP50", "mAP50_95"} <= row.keys():
            errs.append(f"per_class.{cls} needs P, R, mAP50, mAP50_95")
    if not {"preprocess", "inference", "postprocess"} <= set(d.get("speed_ms") or {}):
        errs.append("speed_ms needs preprocess, inference, postprocess")
    if "weights" in d and d["weights"] != "weights/best.pt":
        errs.append("weights must be 'weights/best.pt'")
    return errs


def validate_summary(path: Path) -> list[str]:
    """Check results/unseen/summary.json (§4.5)."""
    d, errs = _load_json(path)
    if d is None:
        return errs
    errs = [f"missing key '{k}'" for k in SUMMARY_KEYS if k not in d]
    if d.get("weights") not in (None, "weights/best.pt"):
        errs.append("summary must use weights/best.pt (never yolov8s.pt)")
    for k in ("det_recall", "mean_conf", "color_top1_acc", "color_top2_acc"):
        if k in d and not _is_frac(d[k]):
            errs.append(f"{k} must be a number in [0, 1]")
    if "midterm_baseline_acc" in d and d["midterm_baseline_acc"] != 0.83:
        errs.append("midterm_baseline_acc must be 0.83")
    return errs


def validate_csv(path: Path, header: list[str]) -> list[str]:
    """Check a CSV's header row (and manifest ``lighting`` values)."""
    with path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    if not rows:
        return ["empty file (needs header)"]
    if [h.strip() for h in rows[0]] != header:
        return [f"header {rows[0]} != {header}"]
    errs: list[str] = []
    if path.name == "manifest.csv":
        li = header.index("lighting")
        for n, row in enumerate(rows[1:], start=2):
            if row and len(row) > li and row[li] not in LIGHTING:
                errs.append(f"line {n}: lighting '{row[li]}' not in {sorted(LIGHTING)}")
    return errs


def validate_handoff(path: Path, stream: str) -> list[str]:
    """Check ``docs/handoff/<stream>.md``: well-formed entries, all sent by ``stream``, in time order."""
    errs: list[str] = []
    last = ""
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not ENTRY_START.match(line):
            continue
        m = ENTRY.match(line)
        if not m:
            errs.append(f"line {n}: not 'YYYY-MM-DD HH:MM | from Dev X → Dev Y | request | status'")
            continue
        when, sender = m.group(1), m.group(2)
        if sender != stream:
            errs.append(f"line {n}: entry from Dev {sender} belongs in {handoff_file(sender)}")
        if when < last:
            errs.append(f"line {n}: {when} is earlier than the line above ({last}); append at the bottom")
        last = max(last, when)
    return errs


def validate_handoff_index(path: Path) -> list[str]:
    """``docs/HANDOFF.md`` is an index only: entries must live in ``docs/handoff/<X>.md``."""
    lines = [n for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
             if ENTRY_START.match(line)]
    return [f"line {n}: handoff entries go in docs/handoff/<X>.md, not the index" for n in lines]


def check_append_only(root: Path, rel: str, base_ref: str = HANDOFF_BASE_REF) -> list[str]:
    """``rel`` must equal its ``base_ref`` version plus lines added at the bottom (skipped if absent there)."""
    old = _git(root, "show", f"{base_ref}:{rel}")
    if old is None:
        return []
    new = (root / rel).read_text(encoding="utf-8")
    old_lines, new_lines = old.splitlines(), new.splitlines()
    if new_lines[: len(old_lines)] != old_lines:
        return [f"existing lines changed vs {base_ref}; the file is append-only (add new lines at the bottom)"]
    return []


VALIDATORS: dict[str, Callable[[Path], list[str]]] = {
    "data/data.yaml": validate_data_yaml,
    "results/dataset/stats.json": validate_stats,
    "results/metrics/metrics_val.json": validate_metrics,
    "results/metrics/metrics_test.json": validate_metrics,
    "results/unseen/summary.json": validate_summary,
    **{p: (lambda path, h=h: validate_csv(path, h)) for p, h in CSV_HEADERS.items()},
    **{handoff_file(s): (lambda path, s=s: validate_handoff(path, s)) for s in STREAM_FILES},
    HANDOFF_INDEX: validate_handoff_index,
}


# ---- repo hygiene (stream D) ----------------------------------------------------
def _git(root: Path, *args: str) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True,
                              text=True, encoding="utf-8").stdout
    except (OSError, subprocess.CalledProcessError):
        return None


def check_hygiene(root: Path, rep: Report) -> None:
    """Frozen files, tracked large files, tracked datasets/runs, AI files location."""
    tracked = _git(root, "ls-files", "-s")
    if tracked is None:
        rep.add("WARN", "D", "git", "not a git checkout; hygiene checks skipped")
        return
    blobs = {line.split("\t", 1)[1]: line.split()[1] for line in tracked.splitlines() if "\t" in line}
    for f, blob in FROZEN_BLOBS.items():
        if blobs.get(f) != blob:
            rep.add("FAIL", "D", f, "frozen midterm file changed or missing")
        elif _git(root, "diff", "--quiet", "HEAD", "--", f) is None:
            rep.add("FAIL", "D", f, "frozen midterm file has uncommitted edits")
        else:
            rep.add("PASS", "D", f, "frozen file unchanged")
    big = [f for f in blobs if (root / f).is_file() and (root / f).stat().st_size > MAX_TRACKED_BYTES]
    bad_dirs = [f for f in blobs if f.split("/", 1)[0] in {"datasets", "runs"}]
    stray_ai = [f for f in blobs if f.rsplit("/", 1)[-1] in {"CLAUDE.md", "PROMPTS.md", "AI_NOTES.md"}
                and not f.startswith("ai/") and f != "CLAUDE.md"]
    for label, items in (("tracked file > 25 MB", big), ("datasets/ or runs/ tracked", bad_dirs),
                         ("AI instruction file outside ai/", stray_ai)):
        if items:
            rep.add("FAIL", "D", "hygiene", f"{label}: {', '.join(items[:5])}")
        else:
            rep.add("PASS", "D", "hygiene", f"no {label}")
    stub = root / "CLAUDE.md"
    if stub.is_file() and stub.read_text(encoding="utf-8").strip() != "@ai/CLAUDE.md":
        rep.add("FAIL", "D", "CLAUDE.md", "root CLAUDE.md must only contain '@ai/CLAUDE.md'")


def run(streams: list[str], root: Path = REPO_ROOT) -> Report:
    """Run every check for ``streams`` against the repo at ``root``."""
    rep = Report()
    for s in streams:
        for rel in STREAM_FILES[s]:
            p = root / rel
            if not p.exists():
                rep.add("WARN", s, rel, "missing (not yet produced)")
                continue
            if p.suffix in {".py", ".md", ".csv", ".ipynb", ".yaml", ".txt", ".json"}:
                try:
                    if STUB_MARKER in p.read_text(encoding="utf-8", errors="ignore"):
                        rep.add("WARN", s, rel, "scaffold stub, not implemented yet")
                        continue
                except OSError:
                    pass
            errs = VALIDATORS[rel](p) if rel in VALIDATORS else []
            if rel.startswith("docs/handoff/"):
                errs += check_append_only(root, rel)
            if errs:
                for e in errs:
                    rep.add("FAIL", s, rel, e)
            else:
                rep.add("PASS", s, rel, "ok")
        if s == "D":
            check_hygiene(root, rep)
    return rep


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; see the module docstring."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stream", choices=["A", "B", "C", "D", "all"], default="all", help="stream to check")
    ap.add_argument("--root", type=Path, default=REPO_ROOT, help="repo root (default: this repo)")
    ap.add_argument("--strict", action="store_true", help="treat WARN as failure (use for D5)")
    ap.add_argument("--quiet", action="store_true", help="print only WARN and FAIL lines")
    args = ap.parse_args(argv)

    streams = ["A", "B", "C", "D"] if args.stream == "all" else [args.stream]
    rep = run(streams, args.root)
    for level, stream, item, msg in rep.rows:
        if not (args.quiet and level == "PASS"):
            print(f"[{level}] {stream} {item}: {msg}")
    n_pass, n_warn, n_fail = rep.count("PASS"), rep.count("WARN"), rep.count("FAIL")
    print(f"\nsummary: {n_pass} PASS, {n_warn} WARN, {n_fail} FAIL")
    return 1 if n_fail or (args.strict and n_warn) else 0


if __name__ == "__main__":
    sys.exit(main())
