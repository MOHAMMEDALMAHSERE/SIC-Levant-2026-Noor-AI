"""Zahraa vision v1.0 — tests with the REAL YOLOE models (no mocks).
Run from the package root:  python -m pytest -v -rs tests
Needs models/noor_yoloe26n.pt, models/yoloe-26n-seg.pt, models/noor_classes.json and the YOLOE text encoder
models/mobileclip2_b.ts (~254 MB, see README). Depth tests need the Depth Anything model in the HF cache."""
import os
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "tests" / "data"
from frame_tracker import FrameTracker  # noqa: E402


# ---------------------------------------------------------------- tracker (pure python)
def test_tracker_keeps_same_class_objects_apart():
    objs = [{"label": "bus", "bbox": [10, 210, 805, 765], "direction": "center"},
            {"label": "person", "bbox": [37, 370, 235, 905], "direction": "left"},
            {"label": "person", "bbox": [668, 376, 810, 881], "direction": "right"},
            {"label": "person", "bbox": [212, 406, 349, 858], "direction": "slight_left"},
            {"label": "person", "bbox": [0, 540, 78, 890], "direction": "left"}]
    t = FrameTracker()
    for _ in range(3):
        out = t.update({"objects": objs})
    labels = [o["label"] for o in out["objects"]]
    assert out["n_tracks"] == 5 and labels.count("person") == 4


def test_tracker_one_detection_per_track_per_frame():
    t = FrameTracker()
    a = {"label": "chair", "bbox": [100, 100, 200, 300], "direction": "center"}
    b = {"label": "chair", "bbox": [110, 105, 210, 305], "direction": "center"}      # overlapping, same class
    t.update({"objects": [a, b]})
    out = t.update({"objects": [a, b]})
    assert out["n_tracks"] == 2


# ---------------------------------------------------------------- real models
@pytest.fixture(scope="module")
def vs():
    from vision_service import VisionService
    return VisionService(ROOT / "models", device=os.environ.get("NOOR_TEST_DEVICE", "auto"))


def test_detect_bus(vs):
    r = vs.detect((DATA / "bus.jpg").read_bytes())
    labels = [o["label"] for o in r["objects"]]
    assert r["status"] == "ok" and r["image_size"] == [810, 1080]
    assert "bus" in labels and labels.count("person") >= 3
    for o in r["objects"]:
        x1, y1, x2, y2 = o["bbox"]
        assert 0 <= x1 < x2 <= 810 and 0 <= y1 < y2 <= 1080 and 0 < o["confidence"] <= 1


def test_describe_scene_public_output(vs):
    r = vs.analyze((DATA / "zidane.jpg").read_bytes(), "describe_scene")
    assert r["status"] in ("ok", "success", None) or r.get("answer_ar")
    assert r["answer_ar"] and [o["label"] for o in r["objects"]].count("person") >= 2
    assert all(o.get("distance_m") is None for o in r["objects"])          # no unvalidated metres in public output
    assert r["bbox_format"] == "xyxy_pixels_top_left_origin"
    assert "متر" not in r["answer_ar"]


def test_find_object_and_color(vs):
    r = vs.analyze((DATA / "bus.jpg").read_bytes(), "find_object", {"object": "bus"})
    assert r.get("found") is True and r["answer_ar"]
    r = vs.analyze((DATA / "bus.jpg").read_bytes(), "check_color", {"object": "bus"})
    assert r["answer_ar"]


def test_read_text_arabic_logical_order(vs):
    r = vs.analyze((DATA / "sign_exit.jpg").read_bytes(), "read_text")
    truth = (DATA / "sign_exit.txt").read_text(encoding="utf-8").split()
    text = (r.get("text") or r.get("result", {}).get("text") or "")
    assert "مخرج" in text and "الطوارئ" in text, text                     # words in correct (logical) order
    assert "جرخم" not in text and "ئراوطلا" not in text                   # not reversed
    assert sum(w in text.upper() for w in truth) >= len(truth) - 1


@pytest.mark.parametrize("data,code", [(b"", "empty_input"), (b"not an image" * 10, "decode_failed"),
                                       (b"0" * (16 * 1024 * 1024), "too_large"), (None, "invalid_input")])
def test_invalid_input(vs, data, code):
    r = vs.analyze(data)
    assert r["status"] == "error" and r["code"] == code


def test_unsupported_intent(vs):
    assert vs.analyze((DATA / "bus.jpg").read_bytes(), "fly")["code"] == "unsupported_intent"


def test_repeated_calls_stable(vs):
    a = vs.detect((DATA / "bus.jpg").read_bytes())["objects"]
    b = vs.detect((DATA / "bus.jpg").read_bytes())["objects"]
    assert [(o["label"], o["bbox"]) for o in a] == [(o["label"], o["bbox"]) for o in b]


def test_latency_reasonable(vs):
    data = (DATA / "bus.jpg").read_bytes()
    vs.detect(data)
    t = time.perf_counter()
    for _ in range(5):
        vs.detect(data)
    assert (time.perf_counter() - t) / 5 < 3.0


def test_depth_optional_no_metres_spoken():
    if os.environ.get("NOOR_TEST_DEPTH") != "1":
        pytest.skip("depth model test disabled (set NOOR_TEST_DEPTH=1; needs Depth Anything in the HF cache)")
    from vision_service import VisionService
    # bus.jpg is an outdoor street scene -> outdoor metric model (cached on the test laptop since 10 Dec)
    vd = VisionService(ROOT / "models", enable_depth=True, depth_mode=os.environ.get("NOOR_TEST_DEPTH_MODE", "metric_outdoor"))
    assert vd.info().get("depth_error") is None or vd.info().get("depth"), vd.info().get("depth_error")
    r = vd.analyze((DATA / "bus.jpg").read_bytes(), "check_distance", {"object": "bus"})
    assert r["result"]["distance_source"] == "metric_depth_unvalidated"
    assert r["result"]["metric_distance_validated"] is False and "متر" not in (r["answer_ar"] or "")
    assert r["objects"][0]["distance_m"] is None and r["objects"][0]["proximity"] in ("very_close", "close", "far")


def test_gpu_matches_cpu():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    from vision_service import VisionService
    c = VisionService(ROOT / "models", device="cpu").detect((DATA / "bus.jpg").read_bytes())
    g = VisionService(ROOT / "models", device="cuda").detect((DATA / "bus.jpg").read_bytes())
    assert sorted(o["label"] for o in c["objects"]) == sorted(o["label"] for o in g["objects"])
