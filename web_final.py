"""v2 web demo (optional Step C6): the Figma Camera, Upload and Learn screens in Flask.

It runs the same pipeline as ``inference.py``: YOLOv8 detection, then `colorid.analyze_roi`
on every box. Only the user interface is web-based:

* **Camera** (``/camera``): the browser's webcam. Frames go to ``/api/frame`` one at a time,
  and the page draws the Figma overlay itself (yellow boxes, ``box 0.91 · Orange 62%``
  label chips, ``Live · FPS · objects`` pill, toolbar, "Selected object" panel).
  ByteTrack and a per-track `EMASmoother` (alpha = 0.25) keep names steady.
* **Upload** (``/upload``): a JPG or PNG goes to ``/api/upload``; the server returns the
  image annotated by `inference.annotate` and a color table for every detected object.
* **Learn** (``/learn``): what color vision deficiency is and how the tool works.

The demo is meant for a laptop (``127.0.0.1``) and the video. It is not deployed over the
midterm Render service: torch does not fit the free tier's memory.

Examples::

    python web_final.py --weights weights/best.pt --port 5000
    python web_final.py --weights yolov8s.pt          # development fallback, never for results

Then open http://127.0.0.1:5000. Browsers allow webcam access only on ``localhost`` or HTTPS.
"""

from __future__ import annotations

import argparse
import base64
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
from flask import Flask, jsonify, redirect, render_template, request, url_for

import inference
from colorid import EMASmoother
from colorid.types import Detection
from colorid.white_balance import estimate_gains

if TYPE_CHECKING:
    from flask.typing import ResponseReturnValue
    from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
TEMPLATES = ROOT / "templates_final"
MAX_UPLOAD_MB = 16
UPLOAD_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SMOOTH_ALPHA = 0.25


# ----------------------------------------------------------------------------- helpers
def decode_image(data: bytes) -> np.ndarray | None:
    """Decode JPG/PNG/... bytes to a BGR uint8 image; None if the bytes are not an image."""
    if not data:
        return None
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    return img if img is not None and img.size else None


def to_data_url(img: np.ndarray, quality: int = 88) -> str:
    """Encode a BGR image as a ``data:image/jpeg;base64,...`` URL."""
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("could not encode image")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def det_to_dict(d: Detection) -> dict[str, Any]:
    """JSON form of one detection: box, label text (Figma format) and its color shares."""
    c = d.color
    shares = [] if c is None or c.is_unknown else c.shares
    return {
        "class_name": d.class_name,
        "conf": round(d.conf, 4),
        "bbox": list(d.bbox),
        "track_id": d.track_id,
        "label": inference.format_label(d),
        "unknown": not shares,
        "white_balance": "none" if c is None else c.white_balance,
        "colors": [
            {"family": s.family, "shade": s.shade, "percent": round(s.percent, 1), "hex": s.hex, "rgb": list(s.rgb)}
            for s in shares
        ],
    }


# ----------------------------------------------------------------------------- engine
class Engine:
    """Holds the models and the live-camera state; one request runs at a time.

    Two YOLO instances are kept: ``model.track`` registers tracker callbacks on its model for
    good, so the uploads use a separate, tracker-free instance.
    """

    def __init__(self, weights: str, conf: float = 0.25, iou: float = 0.5, imgsz: int = 640,
                 device: str | None = None, white_balance: str = "grayworld") -> None:
        self.weights, self.conf, self.iou, self.imgsz = weights, conf, iou, imgsz
        self.device, self.white_balance = device, white_balance
        self._lock = threading.Lock()
        self._live: YOLO | None = None
        self._still: YOLO | None = None
        self.smoother = EMASmoother(alpha=SMOOTH_ALPHA)
        self.gains: np.ndarray | None = None

    def _model(self, live: bool) -> YOLO:
        if live:
            if self._live is None:
                self._live = inference.load_model(self.weights)
            return self._live
        if self._still is None:
            self._still = inference.load_model(self.weights)
        return self._still

    def check_weights(self) -> None:
        """Load the upload model now, so a bad ``--weights`` fails at start-up, not on first use."""
        with self._lock:
            self._model(live=False)

    @property
    def class_names(self) -> list[str]:
        """The detector's class names in id order (empty until the model is loaded)."""
        if self._still is None:
            return []
        names = self._still.names
        return [str(names[k]) for k in sorted(names)] if isinstance(names, dict) else [str(n) for n in names]

    def analyze(self, frame: np.ndarray, *, live: bool) -> tuple[list[Detection], float]:
        """Detect and name colors; returns the detections (most confident first) and server ms."""
        with self._lock:
            t0 = time.perf_counter()
            dets = inference.detect(self._model(live), frame, conf=self.conf, iou=self.iou, track=live,
                                    imgsz=self.imgsz, device=self.device)
            inference.add_colors(frame, dets, white_balance=self.white_balance,
                                 gains=self.gains if live else None,
                                 smoother=self.smoother if live else None)
            return dets, (time.perf_counter() - t0) * 1000.0

    def reset_live(self) -> None:
        """Forget tracks and smoothed colors (camera switched or page reloaded)."""
        with self._lock:
            if self._live is not None:
                inference.reset_tracker(self._live)
            self.smoother = EMASmoother(alpha=SMOOTH_ALPHA)

    def calibrate(self, frame: np.ndarray | None) -> bool:
        """Lock white-patch gains measured on ``frame``; None clears them. False if not measurable."""
        with self._lock:
            if frame is None:
                self.gains = None
                return True
            gains = estimate_gains(frame, "whitepatch")
            if gains is None:
                return False
            self.gains = gains
            self.smoother = EMASmoother(alpha=SMOOTH_ALPHA)  # old colors were measured without the gains
            return True

    @property
    def wb_label(self) -> str:
        if self.gains is not None:
            return "calibrated white"
        return {"grayworld": "gray-world", "whitepatch": "white-patch"}.get(self.white_balance, self.white_balance)


# ----------------------------------------------------------------------------- app
def _frame_from_request() -> np.ndarray | None:
    f = request.files.get("frame") or request.files.get("file")
    return decode_image(f.read() if f is not None else request.get_data())


def create_app(engine: Engine) -> Flask:
    """Build the Flask app around a ready `Engine`."""
    app = Flask(__name__, template_folder=str(TEMPLATES), static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
    weights_name = Path(engine.weights).as_posix()
    page_ctx = {"weights": weights_name, "alpha": SMOOTH_ALPHA, "dev_weights": weights_name != "weights/best.pt"}

    @app.get("/")
    def index() -> ResponseReturnValue:
        return redirect(url_for("camera"))

    @app.get("/camera")
    def camera() -> ResponseReturnValue:
        return render_template("camera.html", tab="camera", **page_ctx)

    @app.get("/upload")
    def upload() -> ResponseReturnValue:
        return render_template("upload.html", tab="upload", max_mb=MAX_UPLOAD_MB, **page_ctx)

    @app.get("/learn")
    def learn() -> ResponseReturnValue:
        return render_template("learn.html", tab="learn", classes=engine.class_names, **page_ctx)

    @app.post("/api/frame")
    def api_frame() -> ResponseReturnValue:
        frame = _frame_from_request()
        if frame is None:
            return jsonify(error="no image in the request"), 400
        dets, ms = engine.analyze(frame, live=True)
        return jsonify(width=frame.shape[1], height=frame.shape[0], server_ms=round(ms, 1),
                       wb=engine.wb_label, calibrated=engine.gains is not None,
                       detections=[det_to_dict(d) for d in dets])

    @app.post("/api/upload")
    def api_upload() -> ResponseReturnValue:
        f = request.files.get("file")
        if f is None or not f.filename:
            return jsonify(error="choose an image file"), 400
        ext = Path(f.filename).suffix.lower()
        if ext not in UPLOAD_EXTS:
            return jsonify(error=f"{ext or 'this file'} is not supported here: upload a JPG or PNG image "
                                 "(for videos, run inference.py)"), 415
        frame = decode_image(f.read())
        if frame is None:
            return jsonify(error="the file could not be read as an image"), 400
        dets, ms = engine.analyze(frame, live=False)
        n = len(dets)
        annotated = inference.annotate(frame, dets, status=f"{n} object{'s' if n != 1 else ''}")
        return jsonify(file=Path(f.filename).name, width=frame.shape[1], height=frame.shape[0],
                       server_ms=round(ms, 1), wb=engine.wb_label, image=to_data_url(annotated),
                       detections=[det_to_dict(d) for d in dets])

    @app.post("/api/calibrate")
    def api_calibrate() -> ResponseReturnValue:
        if request.args.get("clear"):
            engine.calibrate(None)
            return jsonify(calibrated=False, wb=engine.wb_label)
        frame = _frame_from_request()
        if frame is None:
            return jsonify(error="no image in the request"), 400
        if not engine.calibrate(frame):
            return jsonify(error="no white or gray area found: hold a white sheet in view and try again"), 422
        return jsonify(calibrated=True, wb=engine.wb_label)

    @app.post("/api/reset")
    def api_reset() -> ResponseReturnValue:
        engine.reset_live()
        return jsonify(ok=True)

    @app.errorhandler(413)
    def too_large(_e: Exception) -> ResponseReturnValue:
        return jsonify(error=f"file is larger than {MAX_UPLOAD_MB} MB"), 413

    return app


# ----------------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    """Command-line options (``python web_final.py --help``)."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--weights", default=inference.DEFAULT_WEIGHTS,
                   help="YOLOv8 weights (weights/best.pt; yolov8s.pt only while developing)")
    p.add_argument("--host", default="127.0.0.1", help="address to listen on (0.0.0.0 exposes it to your network)")
    p.add_argument("--port", type=int, default=5000, help="port to listen on")
    p.add_argument("--conf", type=float, default=0.25, help="minimum detection confidence, 0-1")
    p.add_argument("--iou", type=float, default=0.5, help="NMS IoU threshold")
    p.add_argument("--imgsz", type=int, default=640, help="inference size in pixels")
    p.add_argument("--device", default=None, help='"cpu", "0" (first GPU) or empty for automatic')
    p.add_argument("--white-balance", default="grayworld", choices=["none", "grayworld", "whitepatch"],
                   help="per-box white balance passed to analyze_roi")
    p.add_argument("--debug", action="store_true", help="Flask debug mode (auto-reload; never on a shared network)")
    return p


def main(argv: list[str] | None = None) -> int:
    """Start the demo server; returns a process exit code."""
    args = build_parser().parse_args(argv)
    engine = Engine(args.weights, conf=args.conf, iou=args.iou, imgsz=args.imgsz, device=args.device,
                    white_balance=args.white_balance)
    try:
        engine.check_weights()
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    app = create_app(engine)
    print(f"Color Identifier v2 demo on http://{args.host}:{args.port}  (weights: {args.weights})")
    app.run(host=args.host, port=args.port, debug=args.debug, threaded=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
