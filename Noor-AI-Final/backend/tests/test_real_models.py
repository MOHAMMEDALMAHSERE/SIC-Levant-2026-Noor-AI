"""REAL-MODEL integration tests (laptop / deployment machine only).

Run with the main environment after the workers are started (START_NOOR.ps1 or scripts/run_real_tests.ps1):
    $env:NOOR_REAL_TESTS = '1'; python -m pytest -v -rs tests/test_real_models.py
Results and timings are written to .work/real_model_results.json (evidence for the final report).
No stubs: every assertion below is about the output of the actual trained models.
"""
import io
import json
import os
import sys
import time
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # allow "python tests/test_real_models.py"

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # backend/ when run as a plain script

from fastapi.testclient import TestClient  # noqa: E402

try:
    import pytest
except ImportError:          # the laptop's model environment has no pytest: run this file directly instead
    pytest = None

from app.config import ROOT, Settings  # noqa: E402
from app.main import create_app  # noqa: E402

if pytest:
    pytestmark = [pytest.mark.realmodel,
                  pytest.mark.skipif(os.environ.get("NOOR_REAL_TESTS") != "1", reason="set NOOR_REAL_TESTS=1 on the model machine")]
    fixture = pytest.fixture(scope="module")
else:
    def fixture(fn):
        return fn
C = ROOT / "components"
RESULTS = {}
OUT = ROOT / ".work" / "real_model_results.json"


def record(name, **kw):
    RESULTS[name] = kw
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(RESULTS, ensure_ascii=False, indent=1), encoding="utf-8")


@fixture
def client():
    s = Settings(mode="model", preload=("all",), inference_seconds=120, assistant_seconds=180,
                 synthesis_seconds=300, sign_seconds=120)
    with TestClient(create_app(s)) as c:
        t = time.perf_counter()
        deadline = t + 600
        while time.perf_counter() < deadline:
            comps = {x["module"]: x for x in c.get("/api/health").json()["data"]["components"]}
            if all(v["status"] != "loading" for v in comps.values()):
                break
            time.sleep(2)
        rt = c.app.state.runtime
        record("startup", wall_seconds=round(time.perf_counter() - t, 1), components=comps, load=rt.details(),
               sign_worker=rt.workers["sign"].health(0), tts_worker=rt.workers["tts"].health(0))
        yield c
        try:
            import psutil
            rss = psutil.Process().memory_info().rss
        except Exception:  # noqa: BLE001
            rss = None
        try:
            import torch
            vram = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None
        except Exception:  # noqa: BLE001
            vram = None
        record("memory_main_process", rss_mb=rss and round(rss / 2**20), max_cuda_allocated_mb=vram and round(vram / 2**20))


def timed(fn):
    t = time.perf_counter()
    r = fn()
    return r, round((time.perf_counter() - t) * 1000)


def test_all_components_ready(client):
    comps = {x["module"]: x for x in client.get("/api/health").json()["data"]["components"]}
    assert all(v["status"] == "ready" for v in comps.values()), comps


def test_vision_bus(client):
    img = (C / "vision" / "tests" / "data" / "bus.jpg").read_bytes()
    r, ms = timed(lambda: client.post("/api/vision/analyze", files={"image": ("bus.jpg", img, "image/jpeg")}))
    d = r.json()["data"]
    record("vision_bus", ms=ms, labels=[x["display_text"] for x in d["detections"]], description=d["description"],
           camera_quality=d.get("camera_quality"))
    assert r.status_code == 200 and d["status"] == "analyzed"
    assert {"bus", "person"} <= {x["label_id"] for x in d["detections"]}
    assert "متر" not in (d["description"] or "")


def test_camera_guide_blur_and_dark(client):
    for name, expect in (("clock_motion.png", {"blurry", None}), ("chelsea.png", {"usable", None})):
        img = (C / "camera_guide" / "tests" / "data" / name).read_bytes()
        r = client.post("/api/vision/analyze", files={"image": (name, img, "image/png")})
        q = r.json()["data"]["camera_quality"]
        record("guide_" + name, quality=q)
        assert q["status"] in ("classified", "uncertain") and q["label"] in expect


def test_ocr_read_text(client):
    img = (C / "vision" / "tests" / "data" / "sign_exit.jpg").read_bytes()
    r, ms = timed(lambda: client.post("/api/assistant/ask", files={"text": (None, "اقرأ النص المكتوب"),
                                                                  "image": ("s.jpg", img, "image/jpeg")}))
    d = r.json()["data"]
    record("assistant_read_text", ms=ms, intent=d["intent"], reply=d["response_text"])
    assert r.status_code == 200 and d["intent"] == "read_text"
    assert "مخرج" in d["response_text"] or "EXIT" in d["response_text"].upper()


def test_assistant_text_describe(client):
    img = (C / "vision" / "tests" / "data" / "bus.jpg").read_bytes()
    r, ms = timed(lambda: client.post("/api/assistant/ask", files={"text": (None, "شو قدامي؟"),
                                                                  "image": ("bus.jpg", img, "image/jpeg")}))
    d = r.json()["data"]
    record("assistant_text_describe", ms=ms, intent=d["intent"], reply=d["response_text"],
           stages=[(s["stage"], s["status"]) for s in d["stages"]], camera_quality=d.get("camera_quality"))
    assert r.status_code == 200 and d["status"] == "completed" and d["intent"] == "describe_scene"
    assert "حافلة" in d["response_text"] or "باص" in d["response_text"]


def test_tts_then_stt_then_assistant(client):
    """Genuine chain: XTTS speaks a question, Whisper transcribes it, the assistant answers from the image."""
    r, ms_tts = timed(lambda: client.post("/api/speech/synthesize", json={"text": "شو قدامي؟", "style": "calm"}))
    assert r.status_code == 200 and r.headers["x-execution-mode"] == "model"
    with wave.open(io.BytesIO(r.content)) as w:
        dur = w.getnframes() / w.getframerate()
    audio = r.content
    tr, ms_stt = timed(lambda: client.post("/api/speech/transcribe", files={"audio": ("q.wav", audio, "audio/wav")}))
    t = tr.json()["data"]
    img = (C / "vision" / "tests" / "data" / "bus.jpg").read_bytes()
    a, ms_ask = timed(lambda: client.post("/api/assistant/ask", files={"audio": ("q.wav", audio, "audio/wav"),
                                                                      "image": ("bus.jpg", img, "image/jpeg")}))
    d = a.json()["data"]
    record("chain_tts_stt_assistant", tts_ms=ms_tts, tts_audio_s=round(dur, 2), stt_ms=ms_stt, transcript=t.get("text"),
           ask_ms=ms_ask, ask_transcript=d["transcript"], intent=d["intent"], reply=d["response_text"])
    assert t["status"] == "transcribed" and t["text"]
    assert a.status_code == 200 and d["transcript"]


def test_tts_long_answer(client):
    text = "قدامك ممر طويل، على يمينك باب خشب، وعلى يسارك طاولة عليها كتب. " * 3
    r, ms = timed(lambda: client.post("/api/speech/synthesize", json={"text": text.strip()}))
    with wave.open(io.BytesIO(r.content)) as w:
        dur = w.getnframes() / w.getframerate()
    record("tts_long", ms=ms, audio_s=round(dur, 1))
    assert r.status_code == 200 and dur > 10


def test_sign_recognition_happy(client):
    clip = (C / "sign_recognition" / "tests" / "data" / "happy.mp4").read_bytes()
    r, ms = timed(lambda: client.post("/api/sign/recognize", files={"video": ("happy.mp4", clip, "video/mp4"),
                                                                     "sign_language_id": (None, "asl")}))
    record("sign_happy", ms=ms, http=r.status_code, body=r.json())
    d = r.json()["data"]
    assert r.status_code == 200 and d["status"] == "recognized" and d["prediction"]["gloss"] == "happy"


def test_sign_lookup_sentence_and_video(client):
    r, ms = timed(lambda: client.post("/api/sign/lookup", json={"text": "أريد تناول المثلجات", "sign_language_id": "asl"}))
    d = r.json()["data"]
    record("lookup_sentence", ms=ms, status=d["status"], items=[(i["label_id"], i["display_text"]) for i in d["items"]],
           missing=[m["source_text"] for m in d["missing_units"]])
    assert r.status_code == 200 and {"food", "ice-cream"} <= {i["label_id"] for i in d["items"]}
    v = client.get(d["items"][0]["asset_url"], headers={"Range": "bytes=0-1023"})
    assert v.status_code == 206 and len(v.content) == 1024


def test_unknown_question_is_not_invented(client):
    r = client.post("/api/assistant/ask", files={"text": (None, "ما هو سعر الذهب اليوم")})
    d = r.json()["data"]
    record("assistant_out_of_scope", reply=d["response_text"], status=d["status"], source=d["response_source"])
    assert r.status_code == 200 and d["vision"] is None


if __name__ == "__main__":
    # python tests/test_real_models.py   (from backend/, with the sign and TTS workers running)
    import sys
    import traceback
    tests = [(k, v) for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]
    gen = client.__wrapped__() if hasattr(client, "__wrapped__") else client()
    c = next(gen)
    passed = 0
    for name, fn in tests:
        try:
            fn(c)
            passed += 1
            print("PASS", name, flush=True)
        except Exception as exc:  # noqa: BLE001
            RESULTS.setdefault("failures", {})[name] = f"{type(exc).__name__}: {exc}"[:2000]
            print("FAIL", name, "-", type(exc).__name__, str(exc)[:500], flush=True)
            traceback.print_exc(limit=3)
    try:
        next(gen)
    except StopIteration:
        pass
    record("summary", passed=passed, total=len(tests))
    print(f"{passed}/{len(tests)} real-model checks passed -> {OUT}", flush=True)
    sys.exit(0 if passed == len(tests) else 1)
