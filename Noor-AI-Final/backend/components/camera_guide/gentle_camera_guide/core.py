"""Gentle Camera Guide v0.3.0 - standalone, offline image-quality advisor.

Load once per process with ``GentleCameraGuide.load(model_dir)`` and call
``analyze(image)`` for every frame. Input may be encoded bytes (JPEG/PNG/WebP/BMP/TIFF)
or an already decoded Pillow image. The result is always a plain dict; the guide never
raises for bad input and never maps an error to "usable".

Decision method (selected on validation evidence, see the report):
    * MobileNetV3-Small (v0.2.0 "partial" checkpoint, unchanged) gives class logits.
    * Logits are divided by a temperature fitted on the validation split only.
    * A brightness / Laplacian threshold rule (v0.2.0 combined baseline thresholds) runs
      in parallel at ~1 ms.
    * If both agree and calibrated confidence >= ``min_confidence`` -> "classified".
      Otherwise -> "uncertain" with the most likely label offered as a soft hint.
Softmax confidence, even after temperature scaling on 69 synthetic validation images,
is NOT a calibrated real-world probability. Treat it as a ranking score.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import threading
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MODEL_VERSION = "0.3.0"
LABELS = ("usable", "blurry", "too_dark")
PREPROCESS_ID = "rgb-exif-bilinear256-centercrop224-imagenet-v1"
CHECKPOINT_VERSION = "0.2.0"
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "TIFF"}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

ADVICE = {
    "usable": {"en": "The picture looks clear.", "ar": "الصورة تبدو واضحة."},
    "blurry": {"en": "The picture may be blurry. Try holding the phone steady.",
               "ar": "قد تكون الصورة غير واضحة. حاول تثبيت الهاتف."},
    "too_dark": {"en": "The picture may be too dark. Try moving to better light.",
                 "ar": "قد تكون الصورة مظلمة. حاول الانتقال إلى مكان أكثر إضاءة."},
    "uncertain": {"en": "I am not sure about the picture quality. You can try again or continue.",
                  "ar": "لست متأكداً من جودة الصورة. يمكنك المحاولة مرة أخرى أو المتابعة."},
}


class GuideLoadError(RuntimeError):
    """Raised only at start-up. ``code`` is safe to log; the message may contain paths."""

    def __init__(self, code: str, detail: str):
        super().__init__(detail)
        self.code = code


class InputError(ValueError):
    def __init__(self, code: str, detail: str):
        super().__init__(detail)
        self.code = code


@dataclass(frozen=True)
class Limits:
    max_bytes: int = 10 * 1024 * 1024
    max_pixels: int = 32_000_000
    min_side: int = 32
    max_aspect: float = 8.0


@dataclass(frozen=True)
class Decision:
    temperature: float = 1.0
    min_confidence: float = 0.80
    dark_threshold: float = 47.91066692721459
    blur_threshold: float = 200.28640488655338
    require_agreement: bool = True
    # Physical guard: a frame whose mean luminance is clearly above the darkness threshold
    # cannot be "too_dark". Fixes the v0.2.0 false too_dark on bright textured/motion frames.
    too_dark_veto_brightness: float = 72.0

    @classmethod
    def from_file(cls, path: Path) -> "Decision":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        d = cls(**{k: raw[k] for k in cls.__dataclass_fields__ if k in raw})
        for v in (d.temperature, d.min_confidence, d.dark_threshold, d.blur_threshold, d.too_dark_veto_brightness):
            if not (isinstance(v, (int, float)) and math.isfinite(v) and v >= 0):
                raise ValueError("decision.json contains an invalid number")
        if d.temperature <= 0 or not 0 <= d.min_confidence <= 1:
            raise ValueError("decision.json out of range")
        return d


# ----------------------------------------------------------------------------- input
def decode(data: bytes | bytearray | memoryview | Image.Image, limits: Limits = Limits()) -> Image.Image:
    """Validate and decode to an EXIF-oriented RGB Pillow image (transparency on white)."""
    if isinstance(data, Image.Image):
        image, fmt = data, data.format
        _check_geometry(image.size, limits)
        return _to_rgb(image, fmt)
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise InputError("invalid_input", "Provide encoded image bytes or a Pillow image.")
    data = bytes(data)
    if not data:
        raise InputError("empty_input", "The image is empty.")
    if len(data) > limits.max_bytes:
        raise InputError("too_large", "The image file is too large.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as probe:
                fmt = probe.format
                if fmt not in ALLOWED_FORMATS:
                    raise InputError("unsupported_format", "Unsupported image format.")
                if getattr(probe, "n_frames", 1) != 1:
                    raise InputError("unsupported_format", "A single still image is required.")
                _check_geometry(probe.size, limits)  # header only, before full decode
                probe.verify()
            with Image.open(io.BytesIO(data)) as image:
                image.load()
                return _to_rgb(image, fmt)
    except InputError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise InputError("too_large", "The image has too many pixels.")
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, EOFError):
        raise InputError("decode_failed", "The image could not be decoded.")


def _check_geometry(size, limits: Limits) -> None:
    w, h = size
    if min(w, h) < limits.min_side:
        raise InputError("too_small", "The image is too small.")
    if w * h > limits.max_pixels:
        raise InputError("too_large", "The image has too many pixels.")
    if max(w, h) / min(w, h) > limits.max_aspect:
        raise InputError("invalid_dimensions", "The image shape is not supported.")


def _to_rgb(image: Image.Image, fmt) -> Image.Image:
    if fmt is not None and fmt not in ALLOWED_FORMATS:
        raise InputError("unsupported_format", "Unsupported image format.")
    oriented = ImageOps.exif_transpose(image)
    if "A" in oriented.getbands() or "transparency" in oriented.info:
        rgba = oriented.convert("RGBA")
        return Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")
    return oriented.convert("RGB")


def view(image: Image.Image) -> Image.Image:
    """Torchvision ImageClassification geometry on PIL: short side 256 bilinear, center 224."""
    w, h = image.size
    short = min(w, h)
    size = (256 * w // short, 256 * h // short)
    resized = image.resize(size, Image.Resampling.BILINEAR)
    x, y = (int(round((n - 224) / 2)) for n in size)
    return resized.crop((x, y, x + 224, y + 224))


def tensor_input(image: Image.Image) -> np.ndarray:
    a = np.asarray(view(image), dtype=np.float32) / 255.0
    return ((a - MEAN) / STD).transpose(2, 0, 1)[None].copy()


def quality_features(image: Image.Image) -> tuple[float, float]:
    """Mean luminance and 4-neighbour Laplacian variance on the same 224 view (v0.2.0)."""
    p = np.asarray(view(image).convert("L"), dtype=np.float32)
    c = p[1:-1, 1:-1]
    lap = p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4 * c
    return float(p.mean()), float(lap.var())


# ----------------------------------------------------------------------------- model
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class GentleCameraGuide:
    """Thread-safe after construction (inference is serialised with a lock)."""

    def __init__(self, model, torch, device: str, decision: Decision, limits: Limits, checkpoint_sha256: str):
        self._model, self._torch, self.device = model, torch, device
        self.decision, self.limits = decision, limits
        self.checkpoint_sha256 = checkpoint_sha256
        self._lock = threading.Lock()

    # ---- start-up
    @classmethod
    def load(cls, model_dir: str | Path, device: str = "auto", decision: Decision | None = None,
             limits: Limits = Limits(), expected_sha256: str | None = None, threads: int | None = None):
        d = Path(model_dir)
        ckpt, classes, prep, dec = d / "best.pt", d / "classes.json", d / "preprocessing.json", d / "decision.json"
        if not ckpt.is_file():
            raise GuideLoadError("checkpoint_missing", f"Checkpoint missing: {ckpt}")
        try:
            if tuple(json.loads(classes.read_text(encoding="utf-8"))) != LABELS:
                raise ValueError("classes.json order differs from the model contract")
            if json.loads(prep.read_text(encoding="utf-8")).get("id") != PREPROCESS_ID:
                raise ValueError("preprocessing.json id differs")
            if decision is None:
                decision = Decision.from_file(dec) if dec.is_file() else Decision()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise GuideLoadError("invalid_configuration", str(exc)) from exc
        digest = _sha256(ckpt)
        if expected_sha256 is None:
            sums = d / "SHA256SUMS.txt"
            if sums.is_file():
                for line in sums.read_text(encoding="utf-8").splitlines():
                    parts = line.split()
                    if len(parts) == 2 and parts[1].lstrip("*") == "best.pt":
                        expected_sha256 = parts[0]
        if expected_sha256 and digest != expected_sha256.lower():
            raise GuideLoadError("checksum_mismatch", "Checkpoint SHA-256 does not match")
        try:
            import torch
            from torch import nn
            from torchvision.models import mobilenet_v3_small
        except (ImportError, OSError) as exc:
            raise GuideLoadError("runtime_unavailable", str(exc)) from exc
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise GuideLoadError("device_unavailable", "CUDA requested but not available")
        if threads:
            torch.set_num_threads(int(threads))
        try:
            # weights_only=True: tensors and plain containers only, no arbitrary code.
            data = torch.load(ckpt, map_location="cpu", weights_only=True)
            meta = (data["version"], data["architecture"], data["preprocessing"], tuple(data["labels"]))
            if meta != (CHECKPOINT_VERSION, "mobilenet_v3_small", PREPROCESS_ID, LABELS):
                raise ValueError(f"Checkpoint metadata mismatch: {meta}")
            model = mobilenet_v3_small(weights=None)
            model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(LABELS))
            model.load_state_dict(data["state_dict"], strict=True)
            model = model.to(device).eval()
            with torch.inference_mode():
                out = model(torch.zeros(1, 3, 224, 224, device=device))
            if tuple(out.shape) != (1, 3) or not torch.isfinite(out).all():
                raise RuntimeError("Self-check forward pass failed")
        except Exception as exc:  # noqa: BLE001 - any failure here means unusable model
            raise GuideLoadError("invalid_checkpoint", str(exc)) from exc
        return cls(model, torch, device, decision, limits, digest)

    # ---- inference
    def logits(self, image: Image.Image) -> np.ndarray:
        x = self._torch.from_numpy(tensor_input(image)).to(self.device)
        with self._lock, self._torch.inference_mode():
            out = self._model(x)[0].float().cpu().numpy()
        if out.shape != (3,) or not np.isfinite(out).all():
            raise RuntimeError("invalid logits")
        return out

    def analyze(self, image: bytes | Image.Image) -> dict[str, Any]:
        try:
            rgb = decode(image, self.limits)
        except InputError as exc:
            return {"status": "error", "code": exc.code, "message": str(exc), "model_version": MODEL_VERSION}
        try:
            z = self.logits(rgb) / self.decision.temperature
            p = np.exp(z - z.max()); p /= p.sum()
            brightness, sharpness = quality_features(rgb)
            vetoed = bool(brightness >= self.decision.too_dark_veto_brightness and p.argmax() == 2)
            if brightness >= self.decision.too_dark_veto_brightness:
                p[2] = 0.0
                p /= p.sum()
        except Exception:  # noqa: BLE001 - never leak internals to the client
            return {"status": "error", "code": "inference_failed", "message": "Image analysis failed.",
                    "model_version": MODEL_VERSION}
        i = int(p.argmax())
        label, conf = LABELS[i], float(p[i])
        rule = "too_dark" if brightness < self.decision.dark_threshold else (
            "blurry" if sharpness < self.decision.blur_threshold else "usable")
        agree = rule == label
        confident = conf >= self.decision.min_confidence and (agree or not self.decision.require_agreement)
        base = {
            "model_version": MODEL_VERSION,
            "confidence": round(conf, 4),
            "probabilities": {k: round(float(v), 4) for k, v in zip(LABELS, p)},
            "signals": {"brightness": round(brightness, 2), "sharpness": round(sharpness, 2), "rule_label": rule,
                        "too_dark_vetoed": vetoed},
            "calibrated": False,
        }
        if confident:
            return {"status": "classified", "label": label, "advice": ADVICE[label], **base}
        return {"status": "uncertain", "label": None, "suggested_label": label, "advice": ADVICE["uncertain"], **base}

    def info(self) -> dict[str, Any]:
        return {"model_version": MODEL_VERSION, "device": self.device, "labels": list(LABELS),
                "checkpoint_sha256": self.checkpoint_sha256, "decision": self.decision.__dict__}
