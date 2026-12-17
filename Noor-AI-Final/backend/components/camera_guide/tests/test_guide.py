"""Gentle Camera Guide v0.3.0 tests. Every inference test uses the REAL checkpoint (no mocks).

Run from the package root:  python -m pytest -v tests
Model directory: env GCG_MODEL_DIR, default ./model
"""
import io
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageEnhance, ImageFilter

import gentle_camera_guide as gcg
from gentle_camera_guide.core import tensor_input, view

ROOT = Path(__file__).resolve().parents[1]
MODEL = Path(os.environ.get("GCG_MODEL_DIR", ROOT / "model"))
DATA = Path(__file__).parent / "data"
SHA = "3c05facbf4516f5392b78f010d29d0e3e8ac8b0d11ffbb83ce83eb6e8309bef7"


def png(img):
    b = io.BytesIO(); img.save(b, "PNG"); return b.getvalue()


def jpeg(img, q=92):
    b = io.BytesIO(); img.save(b, "JPEG", quality=q); return b.getvalue()


@pytest.fixture(scope="module")
def guide():
    return gcg.GentleCameraGuide.load(MODEL, device="cpu", threads=2)


@pytest.fixture(scope="module")
def coffee():
    return Image.open(DATA / "coffee.png").convert("RGB")


# ---------------------------------------------------------------- loading / contract
def test_real_checkpoint_digest_and_info(guide):
    assert guide.checkpoint_sha256 == SHA
    info = guide.info()
    assert info["labels"] == ["usable", "blurry", "too_dark"] and info["model_version"] == "0.3.0"


def test_label_mapping_files():
    assert json.loads((MODEL / "classes.json").read_text()) == ["usable", "blurry", "too_dark"]
    assert json.loads((MODEL / "preprocessing.json").read_text())["id"] == gcg.core.PREPROCESS_ID


def test_preprocessing_matches_torchvision(coffee):
    torchvision = pytest.importorskip("torchvision")
    from torchvision.models import MobileNet_V3_Small_Weights
    ref = MobileNet_V3_Small_Weights.IMAGENET1K_V1.transforms()(coffee).numpy()
    assert np.abs(ref - tensor_input(coffee)[0]).max() < 1e-5
    assert view(coffee).size == (224, 224)


def test_missing_checkpoint(tmp_path):
    with pytest.raises(gcg.GuideLoadError) as e:
        gcg.GentleCameraGuide.load(tmp_path)
    assert e.value.code == "checkpoint_missing"


def test_wrong_label_order(tmp_path):
    for f in ("best.pt", "preprocessing.json"):
        shutil.copy(MODEL / f, tmp_path / f)
    (tmp_path / "classes.json").write_text('["blurry","usable","too_dark"]')
    with pytest.raises(gcg.GuideLoadError) as e:
        gcg.GentleCameraGuide.load(tmp_path)
    assert e.value.code == "invalid_configuration"


def test_checksum_mismatch_refused():
    with pytest.raises(gcg.GuideLoadError) as e:
        gcg.GentleCameraGuide.load(MODEL, expected_sha256="0" * 64)
    assert e.value.code == "checksum_mismatch"


def test_corrupt_checkpoint(tmp_path):
    for f in ("classes.json", "preprocessing.json"):
        shutil.copy(MODEL / f, tmp_path / f)
    (tmp_path / "best.pt").write_bytes(b"not a checkpoint")
    with pytest.raises(gcg.GuideLoadError) as e:
        gcg.GentleCameraGuide.load(tmp_path)
    assert e.value.code == "invalid_checkpoint"


# ---------------------------------------------------------------- real inference
def test_valid_png_bytes_structured(guide, coffee):
    r = guide.analyze(png(coffee))
    assert r["status"] == "classified" and r["label"] == "usable"
    assert 0 <= r["confidence"] <= 1 and abs(sum(r["probabilities"].values()) - 1) < 1e-3
    assert r["model_version"] == "0.3.0" and r["calibrated"] is False
    assert set(r["advice"]) == {"en", "ar"}
    assert "path" not in json.dumps(r).lower()


def test_valid_jpeg_bytes(guide, coffee):
    assert guide.analyze(jpeg(coffee))["status"] in ("classified", "uncertain")


def test_dark_image_detected(guide, coffee):
    r = guide.analyze(png(ImageEnhance.Brightness(coffee).enhance(0.12)))
    assert r["status"] == "classified" and r["label"] == "too_dark"


def test_blurred_image_detected(guide):
    cat = Image.open(DATA / "chelsea.png").convert("RGB")
    r = guide.analyze(png(cat.filter(ImageFilter.GaussianBlur(4))))
    assert (r.get("label") or r.get("suggested_label")) == "blurry"


def test_pil_and_bytes_agree(guide, coffee):
    a, b = guide.analyze(coffee), guide.analyze(png(coffee))
    assert a["probabilities"] == b["probabilities"]


def test_consecutive_predictions_deterministic(guide, coffee):
    data = png(coffee)
    results = [guide.analyze(data)["probabilities"] for _ in range(10)]
    assert all(r == results[0] for r in results)


def test_many_frames_stable_and_fast(guide, coffee):
    frames = [png(ImageEnhance.Brightness(coffee).enhance(g)) for g in (0.1, 0.5, 1.0, 1.3)] * 10
    t = time.perf_counter()
    out = [guide.analyze(f) for f in frames]
    per = (time.perf_counter() - t) / len(frames)
    assert all(o["status"] in ("classified", "uncertain") for o in out)
    assert per < 1.0  # generous bound; real timings are in the report


def test_exif_orientation_and_alpha(guide):
    img = Image.open(DATA / "coffee.png").convert("RGBA").resize((300, 200))
    r = guide.analyze(png(img))
    assert r["status"] in ("classified", "uncertain")
    b = io.BytesIO(); src = Image.open(DATA / "coffee.png").convert("RGB")
    exif = src.getexif(); exif[274] = 6; src.save(b, "JPEG", exif=exif)
    assert gcg.decode(b.getvalue()).size == (src.height, src.width)


# ---------------------------------------------------------------- bad input
@pytest.mark.parametrize("data,code", [
    (b"", "empty_input"),
    (b"definitely not an image", "decode_failed"),
    (b"\x89PNG\r\n\x1a\n" + b"\x00" * 64, "decode_failed"),
    (None, "invalid_input"),
    ("C:/secret/path.jpg", "invalid_input"),
])
def test_corrupt_and_invalid_inputs(guide, data, code):
    r = guide.analyze(data)
    assert r["status"] == "error" and r["code"] == code and "label" not in r


def test_truncated_jpeg(guide, coffee):
    r = guide.analyze(jpeg(coffee)[:2000])
    assert r["status"] == "error" and r["code"] == "decode_failed"


def test_unsupported_format(guide):
    b = io.BytesIO(); Image.new("RGB", (64, 64)).save(b, "GIF")
    assert guide.analyze(b.getvalue())["code"] == "unsupported_format"


def test_oversized_bytes(guide):
    assert guide.analyze(b"\xff\xd8" + b"0" * (11 * 1024 * 1024))["code"] == "too_large"


def test_too_many_pixels_rejected_from_header(guide):
    big = Image.new("L", (8000, 4100))  # 32.8 MP, compresses to a few KB
    assert guide.analyze(png(big))["code"] == "too_large"


def test_too_small_and_extreme_aspect(guide):
    assert guide.analyze(png(Image.new("RGB", (16, 16))))["code"] == "too_small"
    assert guide.analyze(png(Image.new("RGB", (2000, 100))))["code"] == "invalid_dimensions"


# ---------------------------------------------------------------- devices
def test_cpu_device(guide):
    assert guide.device == "cpu"


def test_gpu_matches_cpu(guide, coffee):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    gpu = gcg.GentleCameraGuide.load(MODEL, device="cuda")
    a, b = guide.analyze(png(coffee)), gpu.analyze(png(coffee))
    assert a.get("label") == b.get("label")
    assert max(abs(a["probabilities"][k] - b["probabilities"][k]) for k in a["probabilities"]) < 1e-3


# ---------------------------------------------------------------- regression tests for v0.2.0 bugs
def test_regression_real_motion_blur_not_too_dark(guide):
    """v0.2.0 called the genuine camera-motion photo 'too_dark' (0.87) although it is bright."""
    r = guide.analyze((DATA / "clock_motion.png").read_bytes())
    assert r["probabilities"]["too_dark"] == 0.0 and r["signals"]["too_dark_vetoed"] is True
    assert (r.get("label") or r.get("suggested_label")) == "blurry"


def test_regression_bright_texture_never_too_dark(guide):
    """v0.2.0 called the sharp brick texture 'too_dark' with 0.99 confidence."""
    r = guide.analyze((DATA / "brick.png").read_bytes())
    assert r["signals"]["brightness"] > 72 and r.get("label") != "too_dark"
    assert (r.get("label") or r.get("suggested_label")) != "too_dark"


def test_regression_disagreement_becomes_uncertain_not_wrong(guide):
    """Strong JPEG + downscale makes the rule and the CNN disagree -> uncertain, never a silent label."""
    img = Image.open(DATA / "chelsea.png").convert("RGB")
    w, h = img.size
    soft = img.resize((w // 3, h // 3)).resize((w, h), Image.BILINEAR)
    r = guide.analyze(jpeg(soft, 20))
    if r["signals"]["rule_label"] != max(r["probabilities"], key=r["probabilities"].get):
        assert r["status"] == "uncertain"


def test_decision_file_loaded(guide):
    d = guide.decision
    assert d.min_confidence == 0.80 and d.temperature == 1.0 and d.too_dark_veto_brightness == 72.0
