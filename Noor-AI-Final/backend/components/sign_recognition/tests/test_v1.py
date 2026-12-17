"""Mohammed Ali sign recognition v1.0 — REAL model + MediaPipe tests (no mocks).
Run from the package root:  python -m pytest -v tests        (GPU test skips without CUDA)"""
import json, os, sys
from pathlib import Path
import numpy as np
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sign_recognition"))
from sign_recognition_adapter import SignRecognizer  # noqa: E402

MD = Path(os.environ.get("MOALI_MODEL_DIR", ROOT / "model"))
DATA = ROOT / "tests" / "data"


@pytest.fixture(scope="module")
def rec():
    return SignRecognizer.load(MD, device="cpu", arabic_map={"happy": "سعيد"})


def write_video(path, frames, fps=30):
    import cv2
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()


def frames_of(path):
    import cv2
    cap = cv2.VideoCapture(str(path)); out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    cap.release()
    return out


def test_checkpoint_checksums():
    import hashlib
    for line in (MD / "SHA256SUMS.txt").read_text().splitlines():
        h, name = line.split()
        assert hashlib.sha256((MD / name).read_bytes()).hexdigest() == h, name


def test_labels_consistent(rec):
    labels = json.loads((MD / "labels_250_by_id.json").read_text())
    assert rec.words == labels and len(labels) == 250 and rec.words.index("happy") == 105


def test_known_sign_bytes(rec):
    r = rec.recognize_video((DATA / "happy.mp4").read_bytes())
    assert r["status"] == "recognized" and r["label"] == "happy" and r["label_id"] == 105 and r["arabic"] == "سعيد"
    assert 0.45 <= r["confidence"] <= 1 and len(r["top3"]) == 3


def test_known_sign_path(rec):
    r = rec.recognize_video(DATA / "hat.mp4")
    assert r["status"] == "recognized" and r["label"] == "hat"


def test_low_confidence_unknown(rec):
    r = rec.recognize_video(DATA / "jeans-davis.mp4")
    assert r["status"] == "unknown" and r["reason"] == "low_confidence"


def test_no_hands_unknown(rec, tmp_path):
    write_video(tmp_path / "black.mp4", [np.zeros((480, 640, 3), np.uint8)] * 40)
    r = rec.recognize_video(tmp_path / "black.mp4")
    assert r["status"] == "unknown" and r["reason"] == "no_hands"


def test_too_few_hand_frames(rec, tmp_path):
    f = frames_of(DATA / "happy.mp4")
    write_video(tmp_path / "one.mp4", f[:1])
    r = rec.recognize_video(tmp_path / "one.mp4")
    assert r["status"] == "unknown" and r["reason"] in ("too_few_hand_frames", "no_hands")


@pytest.mark.parametrize("data,code", [(b"", "invalid_input"), (b"not a video" * 20, "decode_failed"), (12345, "invalid_input")])
def test_bad_input(rec, data, code):
    assert rec.recognize_video(data) == {"status": "error", "code": code}


def test_truncated_video(rec):
    b = (DATA / "happy.mp4").read_bytes()
    assert rec.recognize_video(b[: len(b) // 3])["status"] in ("error", "unknown")


def test_oversize(rec):
    assert rec.recognize_video(b"0" * (26 * 1024 * 1024))["code"] == "too_large"


def test_too_long(rec, tmp_path):
    write_video(tmp_path / "long.mp4", [np.zeros((120, 160, 3), np.uint8)] * 330, fps=30)  # 11 s
    assert rec.recognize_video(tmp_path / "long.mp4") == {"status": "error", "code": "too_long"}


def test_bad_landmark_shape(rec):
    assert rec.recognize_landmarks(np.zeros((10, 100, 3)))["code"] == "invalid_input"


def test_deterministic(rec):
    assert rec.recognize_video(DATA / "hat.mp4") == rec.recognize_video(DATA / "hat.mp4")


def test_mirrored_input_flag(rec, tmp_path):
    import cv2
    write_video(tmp_path / "mirror.mp4", [cv2.flip(f, 1) for f in frames_of(DATA / "hat.mp4")])
    r = rec.recognize_video(tmp_path / "mirror.mp4", mirrored_input=True)
    assert r["status"] == "recognized" and r["label"] == "hat" and r["preprocessing"]["mirrored_input"] is True


def test_try_rotations_recovers_portrait(rec, tmp_path):
    import cv2
    write_video(tmp_path / "rot.mp4", [cv2.rotate(f, cv2.ROTATE_90_COUNTERCLOCKWISE) for f in frames_of(DATA / "happy.mp4")])
    assert rec.recognize_video(tmp_path / "rot.mp4")["status"] != "recognized"           # default: no guessing
    r = rec.recognize_video(tmp_path / "rot.mp4", try_rotations=True)
    assert r["status"] == "recognized" and r["label"] == "happy" and r["preprocessing"]["rotation"] == 90


def test_crop_option_runs(rec):
    r = rec.recognize_video(DATA / "happy.mp4", crop_to_person=True)
    assert r["status"] in ("recognized", "unknown") and "preprocessing" in r


def test_gpu_matches_cpu(rec):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    g = SignRecognizer.load(MD, device="cuda")
    a, b = rec.recognize_video(DATA / "happy.mp4"), g.recognize_video(DATA / "happy.mp4")
    assert a["label"] == b["label"] and abs(a["confidence"] - b["confidence"]) < 1e-3
