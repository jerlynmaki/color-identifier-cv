"""Tests for inference.py (Step C3).

The overlay, label, CSV and error-handling tests need no model and always run.
The end-to-end smoke test runs `inference.py` on a bundled sample image with
``yolov8n.pt``; it skips when ultralytics is missing or the weights cannot be
downloaded (offline).
"""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import inference  # noqa: E402
from colorid import analyze_roi  # noqa: E402
from colorid.types import ColorShare, Detection  # noqa: E402
from inference import (  # noqa: E402
    CSV_COLUMNS,
    YELLOW,
    add_colors,
    annotate,
    format_label,
    format_secondary,
    load_model,
    prediction_rows,
    render_panel,
    toolbar_layout,
    write_predictions,
)

SAMPLE = ROOT / "samples" / "sample_orange_brown.png"


def scene() -> tuple[np.ndarray, list[Detection]]:
    """Gray background with an orange box; one detection around it, colored by analyze_roi."""
    img = np.full((480, 640, 3), (120, 120, 120), np.uint8)
    img[150:350, 200:360] = (40, 120, 235)  # BGR orange
    det = Detection(class_id=0, class_name="box", conf=0.91, bbox=(190, 140, 370, 360))
    add_colors(img, [det])
    return img, [det]


def test_label_format_matches_figma() -> None:
    _, dets = scene()
    d = dets[0]
    assert d.color is not None and d.color.dominant.family == "Orange"
    label = format_label(d)
    assert label.startswith("box 0.91 · Orange ")
    assert label.endswith("%")


def test_label_unknown_color() -> None:
    d = Detection(0, "bottle", 0.5, (0, 0, 2, 2))
    assert format_label(d) == "bottle 0.50 · Unknown"
    d.color = analyze_roi(np.zeros((10, 10, 3), np.uint8), (0, 0, 1, 1))
    assert format_label(d) == "bottle 0.50 · Unknown"


def test_annotate_draws_yellow_box_same_size() -> None:
    img, dets = scene()
    out = annotate(img, dets, status="Live · 24 FPS · 1 object", toolbar=True)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert not np.array_equal(out, img)
    yellow_bgr = np.array(YELLOW[::-1])
    assert (np.abs(out[250, 189:194].astype(int) - yellow_bgr).sum(axis=1) < 30).any()  # left box edge
    assert np.array_equal(img[0, 0], (120, 120, 120))  # input untouched


def test_annotate_label_above_top_edge_fallback() -> None:
    img = np.full((240, 320, 3), 200, np.uint8)
    d = Detection(0, "cup", 0.8, (10, 0, 100, 100))  # no room above: chip goes inside
    out = annotate(img, [d])
    assert out.shape == img.shape


def test_toolbar_fits_and_has_all_buttons() -> None:
    for w, h in ((640, 480), (1280, 720), (320, 240)):
        lay = toolbar_layout(w, h)
        assert list(lay) == ["Freeze", "Calibrate white", "Switch camera", "Mirror", "Save"]
        for x1, y1, x2, y2 in lay.values():
            assert 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h


def test_panel_height_and_empty() -> None:
    _, dets = scene()
    p = render_panel(dets, 480)
    assert p.shape[0] == 480 and p.shape[2] == 3
    assert render_panel([], 480).shape[0] == 480


def test_prediction_rows_schema_and_merge(tmp_path: Path) -> None:
    _, dets = scene()
    dets[0].color.secondary = [ColorShare("Saddle Brown", "Brown", 24.0, (139, 69, 19), "#8B4513")]
    assert format_secondary(dets[0].color) == "Brown:24.0"
    rows = prediction_rows("test_media/unseen/images/a.jpg", 0, dets)
    assert set(rows[0]) == set(CSV_COLUMNS)
    out = tmp_path / "predictions.csv"
    write_predictions(out, rows, {"test_media/unseen/images/a.jpg"})
    write_predictions(out, prediction_rows("v.mp4", 3, dets), {"v.mp4"})  # second run appends
    write_predictions(out, rows, {"test_media/unseen/images/a.jpg"})  # re-run replaces, no duplicates
    with out.open(newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        assert rd.fieldnames == CSV_COLUMNS
        got = list(rd)
    assert sorted(r["file"] for r in got) == ["test_media/unseen/images/a.jpg", "v.mp4"]


def test_missing_weights_clear_error() -> None:
    with pytest.raises(FileNotFoundError, match="Step B2"):
        load_model("weights/does_not_exist/weights/best.pt")
    with pytest.raises(FileNotFoundError, match="not found"):
        load_model("nope/model.pt")


def test_cli_missing_weights_exit_code(capsys: pytest.CaptureFixture[str]) -> None:
    rc = inference.main(["--weights", "missing/weights/best.pt", "--source", str(SAMPLE)])
    assert rc == 2
    assert "yolov8s.pt" in capsys.readouterr().err


def test_help_lists_every_option() -> None:
    text = inference.build_parser().format_help()
    for opt in ("--weights", "--source", "--conf", "--iou", "--save-dir", "--csv", "--show", "--track", "--wb"):
        assert opt in text


def test_end_to_end_smoke(tmp_path: Path) -> None:
    """inference.py on a bundled image with yolov8n.pt (skips offline)."""
    pytest.importorskip("ultralytics")
    try:
        load_model("yolov8n.pt")  # downloads on first use
    except Exception as e:  # noqa: BLE001 - offline / download blocked
        pytest.skip(f"yolov8n.pt unavailable: {e}")
    rc = subprocess.run(
        [sys.executable, str(ROOT / "inference.py"), "--weights", "yolov8n.pt", "--source", str(SAMPLE),
         "--save-dir", str(tmp_path), "--csv", "--device", "cpu"],
        cwd=ROOT, capture_output=True, text=True, timeout=300,
    )
    assert rc.returncode == 0, rc.stderr
    assert (tmp_path / "annotated" / f"{SAMPLE.stem}.jpg").exists()
    assert (tmp_path / "inference_run.json").exists()
    with (tmp_path / "predictions.csv").open(newline="", encoding="utf-8") as f:
        assert csv.DictReader(f).fieldnames == CSV_COLUMNS


# ----------------------------------------------------------------------------- web_final.py (Step C6)
class _StubEngine:
    """Stands in for web_final.Engine: returns the `scene` detection, no model needed."""

    weights = "weights/best.pt"
    wb_label = "gray-world"
    class_names = ["bottle", "cup"]
    gains = None

    def analyze(self, frame: np.ndarray, *, live: bool) -> tuple[list[Detection], float]:
        img, dets = scene()
        return dets, 1.0

    def reset_live(self) -> None:
        pass

    def calibrate(self, frame: np.ndarray | None) -> bool:
        return frame is None or bool(frame.mean() > 0)


@pytest.fixture
def web_client():  # noqa: ANN201 - Flask test client
    pytest.importorskip("flask")
    import web_final  # noqa: PLC0415

    app = web_final.create_app(_StubEngine())  # type: ignore[arg-type]
    app.testing = True
    return app.test_client()


def _png_bytes() -> bytes:
    import cv2  # noqa: PLC0415

    ok, buf = cv2.imencode(".png", scene()[0])
    assert ok
    return buf.tobytes()


def test_web_pages_render(web_client) -> None:  # noqa: ANN001
    assert web_client.get("/").status_code == 302
    for path, text in [("/camera", b"Calibrate white"), ("/upload", b"Choose file"), ("/learn", b"How the tool works")]:
        r = web_client.get(path)
        assert r.status_code == 200 and text in r.data
        assert b"Color Identifier" in r.data and b"v2 \xc2\xb7 YOLOv8" in r.data


def test_web_upload_returns_annotated_image_and_figma_labels(web_client) -> None:  # noqa: ANN001
    import io  # noqa: PLC0415

    r = web_client.post("/api/upload", data={"file": (io.BytesIO(_png_bytes()), "IMG_0412.png")},
                        content_type="multipart/form-data")
    assert r.status_code == 200, r.json
    j = r.json
    assert j["file"] == "IMG_0412.png" and j["image"].startswith("data:image/jpeg;base64,")
    d = j["detections"][0]
    assert d["label"].startswith("box 0.91 · ") and d["colors"][0]["family"] == "Orange"
    assert set(d["colors"][0]) == {"family", "shade", "percent", "hex", "rgb"}


def test_web_upload_rejects_video_and_garbage(web_client) -> None:  # noqa: ANN001
    import io  # noqa: PLC0415

    r = web_client.post("/api/upload", data={"file": (io.BytesIO(b"x"), "clip.mp4")},
                        content_type="multipart/form-data")
    assert r.status_code == 415 and "JPG or PNG" in r.json["error"]
    r = web_client.post("/api/upload", data={"file": (io.BytesIO(b"not an image"), "a.png")},
                        content_type="multipart/form-data")
    assert r.status_code == 400


def test_web_live_frame_and_calibrate(web_client) -> None:  # noqa: ANN001
    import io  # noqa: PLC0415

    r = web_client.post("/api/frame", data={"frame": (io.BytesIO(_png_bytes()), "f.jpg")},
                        content_type="multipart/form-data")
    assert r.status_code == 200 and r.json["width"] == 640 and len(r.json["detections"]) == 1
    assert web_client.post("/api/frame", data=b"").status_code == 400
    assert web_client.post("/api/calibrate?clear=1").json["calibrated"] is False
    assert web_client.post("/api/reset").json["ok"] is True


def test_web_missing_weights_exit_code(capsys: pytest.CaptureFixture[str]) -> None:
    pytest.importorskip("flask")
    import web_final  # noqa: PLC0415

    assert web_final.main(["--weights", "weights/does_not_exist.pt"]) == 2
    assert "weights file not found" in capsys.readouterr().err


def test_web_upload_end_to_end_best_pt() -> None:
    """Real Engine + weights/best.pt on a bundled image (skips when the weights are not present)."""
    pytest.importorskip("flask")
    pytest.importorskip("ultralytics")
    if not (ROOT / "weights" / "best.pt").exists():
        pytest.skip("weights/best.pt not present")
    import io  # noqa: PLC0415

    import web_final  # noqa: PLC0415

    engine = web_final.Engine(str(ROOT / "weights" / "best.pt"), device="cpu")
    engine.check_weights()
    assert len(engine.class_names) == 8
    client = web_final.create_app(engine).test_client()
    r = client.post("/api/upload", data={"file": (io.BytesIO(SAMPLE.read_bytes()), SAMPLE.name)},
                    content_type="multipart/form-data")
    assert r.status_code == 200, r.json
    assert r.json["image"].startswith("data:image/jpeg;base64,")
    assert b"bottle" in client.get("/learn").data
