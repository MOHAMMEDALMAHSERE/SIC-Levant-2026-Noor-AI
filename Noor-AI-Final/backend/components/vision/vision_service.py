"""Noor AI vision — standalone integration entry point (v1.0).

Original vision module (noor_vision.py, YOLOE-26n training, 6 intents): Zahraa Altekreeti.
This thin service layer (input validation, configurable heavy parts, public JSON): independent integration work, 13 Dec 2026.

    from vision_service import VisionService
    vs = VisionService(models_dir="models", device="auto", enable_depth=False, enable_blip=False)   # once
    vs.detect(image_bytes)                                       # objects + boxes only
    vs.analyze(image_bytes, intent="describe_scene")             # any of the 6 intents (answer_ar + objects)
    vs.analyze(image_bytes, intent="read_text")                  # OCR (EasyOCR ar+en), Arabic in logical order

Bounding boxes: [x1, y1, x2, y2] in PIXELS of the decoded input image (origin top-left, x to the right, y down).
Distances: metric depth is NOT calibrated. Public results drop metre values unless include_unvalidated_distance=True;
`proximity` (very_close / close / far) is always given.
"""
from __future__ import annotations

import io
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
MAX_BYTES = 15 * 1024 * 1024
MAX_PIXELS = 40_000_000
INTENTS = ("describe_scene", "check_color", "read_text", "check_distance", "find_object", "check_obstacles")


@contextmanager
def _cwd(path: Path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def _error(code: str, message: str) -> dict:
    return {"status": "error", "code": code, "message": message}


class VisionService:
    def __init__(self, models_dir=HERE / "models", device: str = "auto", enable_depth: bool = False,
                 depth_mode: str = "metric_indoor", enable_blip: bool = False, ocr_engine: str = "easyocr",
                 include_unvalidated_distance: bool = False):
        import os, sys
        # never let ultralytics pip-install packages at run time (it installed pi-heif during the 13 Dec laptop test)
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        sys.path.insert(0, str(HERE))
        from noor_vision import VisionConfig, VisionProcessor
        md = Path(models_dir).resolve()
        cfg = VisionConfig()
        cfg.yoloe_weights = str(md / "yoloe-26n-seg.pt")
        cfg.trained_weights = str(md / "noor_yoloe26n.pt")
        cfg.trained_classes_json = str(md / "noor_classes.json")
        cfg.depth_mode = depth_mode if enable_depth else "none"
        cfg.use_blip = bool(enable_blip)
        cfg.ocr_engine = ocr_engine
        cfg.device = None if device == "auto" else device
        for f in ("yoloe-26n-seg.pt", "noor_yoloe26n.pt", "noor_classes.json"):
            if not (md / f).is_file():
                raise FileNotFoundError(f"vision model file missing: {f}")
        self.include_unvalidated_distance = include_unvalidated_distance
        t = time.perf_counter()
        # YOLOE's text encoder (mobileclip2_b.ts, ~254 MB) is looked up in the working directory; if it is in
        # models_dir it is used from there (offline). Otherwise ultralytics downloads it on first start.
        with _cwd(md):
            self.vp = VisionProcessor(cfg, load_depth=enable_depth)
        self.load_seconds = round(time.perf_counter() - t, 2)
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _validate(data) -> Optional[dict]:
        if isinstance(data, (bytes, bytearray)):
            if not data:
                return _error("empty_input", "The image is empty.")
            if len(data) > MAX_BYTES:
                return _error("too_large", "The image file is too large.")
            try:
                from PIL import Image
                with Image.open(io.BytesIO(bytes(data))) as im:
                    w, h = im.size
                    im.verify()
            except Exception:  # noqa: BLE001
                return _error("decode_failed", "The image could not be decoded.")
            if w * h > MAX_PIXELS or min(w, h) < 32:
                return _error("invalid_dimensions", "Unsupported image size.")
            return None
        if hasattr(data, "shape"):                     # numpy BGR frame
            return None
        return _error("invalid_input", "Provide encoded image bytes or a BGR numpy array.")

    def _public(self, res: dict) -> dict:
        if not self.include_unvalidated_distance:
            for o in (res.get("objects") or []) + (res.get("result", {}).get("matches") or []):
                if isinstance(o, dict) and o.get("distance_m") is not None:
                    o["distance_m"] = None
            for d in (res, res.get("result", {})):
                for k in ("clear_ahead_m", "distance_m"):
                    if d.get(k) is not None:
                        d[k] = None
        res["bbox_format"] = "xyxy_pixels_top_left_origin"
        return res

    # ------------------------------------------------------------------ public API
    def analyze(self, image, intent: str = "describe_scene", entities: Optional[dict] = None,
                internal: bool = False) -> dict:
        """internal=True keeps the (unvalidated) distance estimates for server-side logic such as
        hybrid_responder hazard alerts / near-far wording; never return that result to a client as metres."""
        err = self._validate(image)
        if err:
            return err
        if intent not in INTENTS:
            return _error("unsupported_intent", f"intent must be one of {list(INTENTS)}")
        try:
            with self._lock:
                res = self.vp.process(bytes(image) if isinstance(image, (bytes, bytearray)) else image,
                                      {"intent": intent, "entities": dict(entities or {})})
        except Exception as exc:  # noqa: BLE001
            return _error("inference_failed", type(exc).__name__)
        if internal:
            res["bbox_format"] = "xyxy_pixels_top_left_origin"
            return res
        return self._public(res)

    def detect(self, image) -> dict:
        err = self._validate(image)
        if err:
            return err
        from noor_vision import to_bgr
        try:
            t = time.perf_counter()
            bgr = to_bgr(bytes(image) if isinstance(image, (bytes, bytearray)) else image)
            h, w = bgr.shape[:2]
            with self._lock:
                dets = self.vp.detect(bgr)
            objs = []
            for d in dets:
                x1, y1, x2, y2 = (round(float(v), 1) for v in d["bbox"])
                cx = (x1 + x2) / 2
                objs.append({"label": d["label"], "label_ar": __import__("noor_vision").ar_name(d["label"]),
                             "confidence": round(float(d["confidence"]), 3), "bbox": [x1, y1, x2, y2],
                             "direction": __import__("noor_vision").direction_of(cx, w), "source": d.get("source", "yoloe")})
            return {"status": "ok", "image_size": [w, h], "objects": objs, "bbox_format": "xyxy_pixels_top_left_origin",
                    "timing_ms": round((time.perf_counter() - t) * 1000, 1)}
        except Exception as exc:  # noqa: BLE001
            return _error("inference_failed", type(exc).__name__)

    def info(self) -> dict:
        i = self.vp.model_info()
        i.update(load_seconds=self.load_seconds, metric_distance_exposed=self.include_unvalidated_distance)
        return i
