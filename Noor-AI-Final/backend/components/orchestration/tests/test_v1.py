"""Orchestration tests with REAL vision, Whisper and intent models (no mocks). Needs the sibling packages:
NOOR_VISION_PKG (default ../Noor-AI-Zahraa-Vision-Integration-v1.0), NOOR_STT_PKG (default ../Noor-AI-Mohammad-Saleh-STT-Integration-v1.0)."""
import os, sys
from pathlib import Path
import pytest
ROOT = Path(__file__).resolve().parents[1]
VP = Path(os.environ.get("NOOR_VISION_PKG", ROOT.parent / "Noor-AI-Zahraa-Vision-Integration-v1.0"))
SP = Path(os.environ.get("NOOR_STT_PKG", ROOT.parent / "Noor-AI-Mohammad-Saleh-STT-Integration-v1.0"))
for p in (ROOT, VP, SP):
    sys.path.insert(0, str(p))


@pytest.fixture(scope="module")
def parts():
    from vision_service import VisionService
    from stt_service import SpeechToText, IntentService
    return VisionService(VP / "models"), SpeechToText(), IntentService(SP / "models")


@pytest.fixture(scope="module")
def asst(parts):
    from assistant_pipeline import Assistant
    v, s, n = parts
    return Assistant(vision=v, stt=s, nlu=n)


BUS = lambda: (VP / "tests/data/bus.jpg").read_bytes()


def test_text_question_with_image(asst):
    r = asst.ask(text="شو قدامي؟", image=BUS())
    assert r["status"] == "ok" and r["reply_ar"] and r["stages"]["intent"]["intent"] == "describe_scene"
    assert any(w in r["reply_ar"] for w in ("حافلة", "باص", "شخص", "أشخاص"))
    assert "متر" not in r["reply_ar"]


def test_audio_question(asst):
    r = asst.ask(audio=(SP / "tests/data/warning.wav").read_bytes(), image=BUS())
    assert r["stages"]["stt"]["status"] == "transcribed" and r["status"] in ("ok", "needs_image")


def test_vision_question_without_image(asst):
    r = asst.ask(text="شو قدامي؟")
    assert r["status"] == "needs_image"


def test_vision_unavailable_degrades(parts):
    from assistant_pipeline import Assistant
    _, s, n = parts
    r = Assistant(vision=None, stt=s, nlu=n).ask(text="شو قدامي؟", image=BUS())
    assert r["status"] == "unsupported" and r["code"] == "vision_unavailable"


def test_silence_no_invented_answer(asst):
    import io, wave
    import numpy as np
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(np.zeros(32000, "<i2").tobytes())
    r = asst.ask(audio=b.getvalue(), image=BUS())
    assert r["status"] == "no_speech" and r.get("reply_ar") is None


def test_bad_image(asst):
    r = asst.ask(text="شو قدامي؟", image=b"garbage")
    assert r["status"] == "error" and r["code"].startswith("vision_")


def test_first_frame_question_noor_app(parts):
    """noor_app fix: the first question on the first frame answers from that frame (10 Dec bug: 'nothing')."""
    import noor_app as na, hybrid_responder as hr
    v, _, n = parts
    src = na.StillImage(str(VP / "tests/data/bus.jpg"))
    app = na.NoorAssistant(v.vp, hr.HybridResponder(hr.HybridConfig(), None), src, na.Speaker(tts=False))
    stt = n.predict("شو قدامي؟")
    reply = app.handle(stt)
    app.stop()
    assert reply.text and "لا أرى" not in reply.text, reply.text
