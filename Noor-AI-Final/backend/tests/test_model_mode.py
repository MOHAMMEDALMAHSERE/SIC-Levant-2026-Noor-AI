"""NOOR_MODE=model wiring tests with STUB components (no ML libraries needed).

These check the integration layer only: contracts, mapping, error states, workers, media serving.
Real-model behaviour is tested separately by tests/test_real_models.py on the laptop (NOOR_REAL_TESTS=1).
"""
import io
import json
import math
import shutil
import socket
import struct
import sys
import threading
import time
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import ROOT, Settings
from app.main import create_app

sys.path.insert(0, str(ROOT / "workers"))
from common import Worker  # noqa: E402

ORCH = ROOT / "components" / "orchestration" / "hybrid_responder.py"
VOCAB = ROOT / "components" / "vocabulary" / "recognition_arabic_labels_verified_names_only.json"
DEMO_MP4 = ROOT / "assets" / "demo.mp4"


def wav(seconds=1.0, rate=16000, amp=3000):
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setparams((1, 2, rate, 0, "NONE", "PCM"))
        w.writeframes(b"".join(struct.pack("<h", int(amp * math.sin(i / 7))) for i in range(int(rate * seconds))))
    return b.getvalue()


def png(w=64, h=48):
    from PIL import Image
    b = io.BytesIO()
    Image.new("RGB", (w, h), (120, 130, 140)).save(b, "PNG")
    return b.getvalue()


STUBS = {
"vision/vision_service.py": '''
FAIL = {"on": False}
class VisionService:
    def __init__(self, models_dir, **kw):
        self.kw = kw
    def analyze(self, data, intent="describe_scene", entities=None, internal=False):
        if FAIL["on"]:
            return {"status": "error", "code": "inference_failed"}
        obj = {"label": "chair", "label_ar": "كرسي", "confidence": 0.91, "bbox": [8, 6, 40, 30],
               "direction": "left", "proximity": "close", "in_path": False,
               "distance_m": 1.7 if internal else None}
        return {"status": "ok", "intent": intent, "objects": [obj, {"label": "wall", "label_ar": "حائط", "bbox": None}],
                "answer_ar": "أرى كرسياً على يسارك.", "result": {}}
''',
"camera_guide/gentle_camera_guide/__init__.py": "",
"camera_guide/gentle_camera_guide/core.py": '''
class GentleCameraGuide:
    @classmethod
    def load(cls, model_dir, device="cpu"):
        return cls()
    def analyze(self, data):
        return {"status": "classified", "label": "blurry", "advice": {"ar": "x", "en": "x"}}
''',
"speech/stt_service.py": '''
class SpeechToText:
    def __init__(self, device="auto"):
        pass
    def transcribe(self, data):
        if len(data) < 2000:
            return {"status": "no_speech", "reason": "too_short", "text": ""}
        return {"status": "transcribed", "text": "شو قدامي؟", "confidence": 0.8}
class IntentService:
    def __init__(self, model_dir, allow_training=False):
        pass
    def predict(self, text):
        base = {"status": "ok", "text": text, "normalized": text, "confidence": 0.9, "source": "svm",
                "is_emergency": False, "needs_confirmation": False, "entities": {}, "raw_intent": None}
        if "قدامي" in text:
            return dict(base, intent="describe_scene", command_id="describe_scene", raw_intent="describe_scene")
        if "مرحبا" in text:
            return dict(base, intent="unknown", command_id=None)
        return dict(base, intent="unknown", command_id=None, confidence=0.2)
''',
"sign_retrieval/backend/sign_lookup.py": '''
from pathlib import Path
V = Path(__file__).parent / "videos"
def lookup_signs(text):
    words = text.split()
    wa, phrases, sids = [], [], []
    for w in words:
        if w == "ماء":
            wa.append({"word": w, "status": "recognized_with_video", "matched_sign_ids": ["water"]})
            phrases.append({"sign_id": "water", "meaning": "ماء", "matched_text": w})
            sids.append("water")
        elif w == "أنا":
            wa.append({"word": w, "status": "ignored", "matched_sign_ids": []})
        else:
            wa.append({"word": w, "status": "unrecognized", "matched_sign_ids": []})
    return {"status": "partial", "sign_ids": sids,
            "video_paths": [{"sign_id": "water", "video_path": str(V / "water.mp4")}] if sids else [],
            "missing_units": [], "missing_videos": [],
            "analysis": {"word_analysis": wa, "recognized_phrases": phrases}}
''',
}


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def start_worker(name, obj, routes, port, delay=0.0):
    def load():
        time.sleep(delay)
        return obj
    w = Worker(name, load, max_body=30 * 1024 * 1024)
    for path, fn in routes.items():
        w.route(path)(fn)
    threading.Thread(target=w.serve, args=("127.0.0.1", port), daemon=True).start()
    for _ in range(100):
        if w.state == "ready":
            break
        time.sleep(0.05)
    return w


@pytest.fixture(scope="module")
def comps(tmp_path_factory):
    root = tmp_path_factory.mktemp("components")
    for rel, code in STUBS.items():
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(code, encoding="utf-8")
    (root / "orchestration").mkdir()
    shutil.copy(ORCH, root / "orchestration" / "hybrid_responder.py")
    (root / "vocabulary").mkdir()
    shutil.copy(VOCAB, root / "vocabulary" / VOCAB.name)
    vids = root / "sign_retrieval" / "backend" / "videos"
    vids.mkdir(parents=True)
    shutil.copy(DEMO_MP4, vids / "water.mp4")
    yield root
    for m in ("vision_service", "stt_service", "sign_lookup", "hybrid_responder", "gentle_camera_guide",
              "gentle_camera_guide.core"):
        sys.modules.pop(m, None)


@pytest.fixture(scope="module")
def workers():
    sp, tp = free_port(), free_port()

    def recognize(_obj, body, q):
        if body[4:8] != b"ftyp":
            return 200, {"status": "error", "code": "decode_failed"}, None
        return 200, {"status": "recognized", "label": "happy", "label_id": 105, "confidence": 0.67}, None

    def synth(_obj, body, _q):
        req = json.loads(body)
        assert req["emotion"] in ("auto", "calm", "warning", "cheerful", "sad")
        return 200, wav(12.0, 24000), "audio/wav"         # longer than the 10 s STT limit on purpose
    start_worker("sign", object(), {"/recognize": recognize}, sp)
    start_worker("tts", object(), {"/synthesize": synth}, tp)
    return sp, tp


@pytest.fixture(scope="module")
def client(comps, workers):
    sp, tp = workers
    settings = Settings(mode="model", components_dir=comps, preload=("none",),
                        sign_worker_url=f"http://127.0.0.1:{sp}", tts_worker_url=f"http://127.0.0.1:{tp}")
    with TestClient(create_app(settings)) as c:
        yield c


def test_health_and_ready_report_real_states(client):
    comps = {c["module"]: c for c in client.get("/api/health").json()["data"]["components"]}
    assert comps["sign"]["status"] == "ready" and comps["tts"]["status"] == "ready"
    assert comps["vision"]["status"] == "loading" and comps["vision"]["detail"] == "not_loaded_yet"
    client.post("/api/vision/analyze", files={"image": ("a.png", png(), "image/png")})
    client.post("/api/intent/predict", json={"text": "مرحبا"})
    client.post("/api/speech/transcribe", files={"audio": ("a.wav", wav(1), "audio/wav")})
    client.post("/api/sign/lookup", json={"text": "ماء", "sign_language_id": "asl"})
    r = client.get("/api/ready")
    assert r.status_code == 200 and r.json()["data"]["models_ready"] is True


def test_vision_maps_boxes_hides_metres_and_adds_quality(client):
    r = client.post("/api/vision/analyze", files={"image": ("a.png", png(64, 48), "image/png")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["meta"]["execution"] == "model"
    d = body["data"]
    assert d["status"] == "analyzed" and len(d["detections"]) == 1          # box-less pseudo-object dropped
    det = d["detections"][0]
    assert det["display_text"] == "كرسي" and det["direction"] == "left" and det["proximity"] == "close"
    assert det["bbox"] == {"x_min": 0.125, "y_min": 0.125, "x_max": 0.625, "y_max": 0.625}
    assert "distance" not in json.dumps(d) and "متر" not in json.dumps(d, ensure_ascii=False)
    assert d["camera_quality"] == {"status": "classified", "label": "blurry", "advice": "الصورة غير واضحة، حاول تثبيت الهاتف."}
    assert d["description"] == "أرى كرسياً على يسارك."


def test_assistant_text_image_grounded_reply(client):
    r = client.post("/api/assistant/ask", files={"text": (None, "شو قدامي؟"), "image": ("a.png", png(), "image/png")})
    d = r.json()["data"]
    assert r.status_code == 200 and d["status"] == "completed" and d["intent"] == "describe_scene"
    assert "كرسي" in d["response_text"] and "متر" not in d["response_text"]
    assert d["camera_quality"]["label"] == "blurry"
    assert any(w["code"] == "CAMERA_QUALITY" for w in r.json()["warnings"])
    assert [s["status"] for s in d["stages"]] == ["skipped", "completed", "completed", "completed", "completed"]


def test_assistant_audio_and_missing_image(client):
    r = client.post("/api/assistant/ask", files={"audio": ("a.wav", wav(1.0), "audio/wav")})
    d = r.json()["data"]
    assert d["transcript"] == "شو قدامي؟" and d["status"] == "needs_clarification"
    assert "صورة" in d["response_text"] and d["vision"] is None


def test_assistant_short_audio_asks_to_repeat(client):
    r = client.post("/api/assistant/ask", files={"audio": ("a.wav", wav(0.02), "audio/wav")})
    d = r.json()["data"]
    assert d["status"] == "needs_clarification" and d["stages"][0]["status"] == "needs_clarification"


def test_assistant_smalltalk_without_vision(client):
    r = client.post("/api/assistant/ask", files={"text": (None, "مرحبا")})
    d = r.json()["data"]
    assert d["status"] == "completed" and d["response_source"] == "smalltalk" and d["vision"] is None


def test_assistant_vision_failure_is_partial_not_invented(client, comps):
    import vision_service
    vision_service.FAIL["on"] = True
    try:
        r = client.post("/api/assistant/ask", files={"text": (None, "شو قدامي؟"), "image": ("a.png", png(), "image/png")})
    finally:
        vision_service.FAIL["on"] = False
    d = r.json()["data"]
    assert d["status"] == "partial" and d["vision"] is None and "كرسي" not in d["response_text"]
    assert d["stages"][3]["status"] == "failed"


def test_lookup_orders_units_and_serves_video_with_range(client):
    r = client.post("/api/sign/lookup", json={"text": "أنا بدي ماء", "sign_language_id": "asl"})
    d = r.json()["data"]
    assert r.status_code == 200 and d["status"] == "partial"
    assert [m["source_text"] for m in d["missing_units"]] == ["بدي"] and d["missing_units"][0]["position"] == 0
    assert d["items"][0]["asset_url"] == "/media/signs/water.mp4" and d["items"][0]["position"] == 1
    v = client.get("/media/signs/water.mp4", headers={"Range": "bytes=0-99"})
    assert v.status_code == 206 and len(v.content) == 100 and v.headers["content-type"] == "video/mp4"
    assert client.get("/media/signs/..%2Fsign_lookup.py").status_code == 404
    assert client.get("/media/signs/missing.mp4").status_code == 404


def test_lookup_only_stop_words_is_unsupported(client):
    d = client.post("/api/sign/lookup", json={"text": "أنا", "sign_language_id": "asl"}).json()["data"]
    assert d["status"] == "unsupported" and d["items"] == []


def test_sign_recognition_through_worker(client):
    r = client.post("/api/sign/recognize", files={"video": ("s.mp4", DEMO_MP4.read_bytes(), "video/mp4"),
                                                   "sign_language_id": (None, "asl")})
    d = r.json()["data"]
    assert r.status_code == 200, r.text
    assert d["status"] == "recognized" and d["prediction"]["gloss"] == "happy"
    assert d["prediction"]["display_text"] == "سعيد"


def test_tts_through_worker_allows_long_audio(client):
    r = client.post("/api/speech/synthesize", json={"text": "مرحبا", "style": "calm"})
    assert r.status_code == 200 and r.headers["x-execution-mode"] == "model"
    with wave.open(io.BytesIO(r.content)) as w:
        assert w.getnframes() / w.getframerate() > 10


def test_unreachable_worker_is_unavailable_not_mocked(comps):
    settings = Settings(mode="model", components_dir=comps, preload=("none",),
                        sign_worker_url="http://127.0.0.1:9", tts_worker_url="http://127.0.0.1:9")
    with TestClient(create_app(settings)) as c:
        r = c.post("/api/speech/synthesize", json={"text": "مرحبا"})
        assert r.status_code == 503 and r.json()["error"]["code"] == "MODEL_UNAVAILABLE"
        comps_ = {x["module"]: x for x in c.get("/api/health").json()["data"]["components"]}
        assert comps_["tts"]["status"] == "unavailable"


def test_disabled_component(comps, workers):
    settings = Settings(mode="model", components_dir=comps, preload=("none",), enabled=("intent",))
    with TestClient(create_app(settings)) as c:
        r = c.post("/api/vision/analyze", files={"image": ("a.png", png(), "image/png")})
        assert r.status_code == 503
        assert c.post("/api/intent/predict", json={"text": "شو قدامي؟"}).json()["data"]["intent"] == "describe_scene"
