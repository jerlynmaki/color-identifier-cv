"""Tests for scripts/verify_contracts.py (CPU only; no dataset or weights needed)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("verify_contracts", ROOT / "scripts" / "verify_contracts.py")
vc = importlib.util.module_from_spec(_spec)
sys.modules["verify_contracts"] = vc
_spec.loader.exec_module(vc)


def test_repo_has_no_fail() -> None:
    rep = vc.run(["A", "B", "C", "D"])
    fails = [r for r in rep.rows if r[0] == "FAIL"]
    assert not fails, fails


def test_missing_artifact_is_warn(tmp_path: Path) -> None:
    rep = vc.run(["B"], root=tmp_path)
    assert rep.count("FAIL") == 0
    assert rep.count("WARN") == len(vc.STREAM_FILES["B"])


def test_data_yaml_validation(tmp_path: Path) -> None:
    good = tmp_path / "good.yaml"
    good.write_text("path: .\ntrain: train/images\nval: valid/images\ntest: test/images\nnc: 2\nnames: [a, b]\n")
    assert vc.validate_data_yaml(good) == []
    bad = tmp_path / "bad.yaml"
    bad.write_text("path: /abs\ntrain: train/images\nval: valid/images\nnc: 3\nnames: [a, b]\n")
    errs = vc.validate_data_yaml(bad)
    assert any("test" in e for e in errs) and any("nc=3" in e for e in errs) and any("path" in e for e in errs)


def test_metrics_validation(tmp_path: Path) -> None:
    m = {"model": "yolov8s", "weights": "weights/best.pt", "split": "val", "epochs": 40, "imgsz": 640,
         "batch": 16, "device": "T4", "precision": 0.8, "recall": 0.7, "mAP50": 0.75, "mAP50_95": 0.5,
         "per_class": {"cup": {"P": 0.8, "R": 0.7, "mAP50": 0.7, "mAP50_95": 0.4}},
         "speed_ms": {"preprocess": 1.0, "inference": 5.0, "postprocess": 1.0}}
    p = tmp_path / "m.json"
    p.write_text(json.dumps(m))
    assert vc.validate_metrics(p) == []
    m["precision"] = 80
    m["weights"] = "yolov8s.pt"
    p.write_text(json.dumps(m))
    errs = vc.validate_metrics(p)
    assert any("precision" in e for e in errs) and any("weights" in e for e in errs)


def test_manifest_lighting(tmp_path: Path) -> None:
    hdr = vc.CSV_HEADERS["test_media/unseen/manifest.csv"]
    p = tmp_path / "manifest.csv"
    p.write_text(",".join(hdr) + "\nimg1.jpg,image,sunny,cup,Red,0,\n")
    assert any("lighting" in e for e in vc.validate_csv(p, hdr))
    p.write_text(",".join(hdr) + "\nimg1.jpg,image,daylight,cup,Red,0,\n")
    assert vc.validate_csv(p, hdr) == []


def test_stub_marker_is_warn(tmp_path: Path) -> None:
    (tmp_path / "train.py").write_text(f'"""{vc.STUB_MARKER}"""\n')
    rep = vc.run(["B"], root=tmp_path)
    assert ("WARN", "B", "train.py", "scaffold stub, not implemented yet") in rep.rows
