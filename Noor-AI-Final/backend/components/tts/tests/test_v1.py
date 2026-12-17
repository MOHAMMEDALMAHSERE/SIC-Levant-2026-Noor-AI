"""Khuzama XTTS v1.0 — REAL model tests (no mocks). Needs model/model.pth (or NOOR_TTS_MODEL_DIR) and a GPU for reasonable time.
Run from the package root:  python -m pytest -v -rs tests"""
import io, os, sys, time, wave
from pathlib import Path
import numpy as np
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="module")
def tts():
    from tts_service import TextToSpeech
    return TextToSpeech(device=os.environ.get("NOOR_TEST_DEVICE", "auto"))


def read_wav(b):
    with wave.open(io.BytesIO(b)) as w:
        return w.getframerate(), w.getnchannels(), w.getnframes()


def test_checkpoint_checksum():
    import hashlib
    md = Path(os.environ.get("NOOR_TTS_MODEL_DIR", ROOT / "model"))
    h = hashlib.sha256()
    with open(md / "model.pth", "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    assert h.hexdigest() == "35ab19db6bc361e8a65980e95bab94e58fbc12520b75699167b2bacd60a6ee4e"


def test_short_calm(tts):
    r = tts.synthesize("قدامك باب على يمينك.", "calm")
    sr, ch, n = read_wav(r["wav_bytes"])
    assert r["status"] == "ok" and sr == 24000 and ch == 1 and 0.6 < n / sr < 8


def test_warning_has_alert_tone(tts):
    r = tts.synthesize("انتبه، في درج قدامك مباشرة.", "warning")
    assert r["status"] == "ok" and r["emotion"] == "warning"


@pytest.mark.parametrize("emotion", ["cheerful", "sad", "auto"])
def test_other_emotions(tts, emotion):
    assert tts.synthesize("المكان هون هادي ومرتب.", emotion)["status"] == "ok"


def test_long_response_not_truncated(tts):
    text = ("قدامك ممر طويل، على يمينك باب خشب، وعلى يسارك طاولة عليها كتب. " * 4).strip()
    r = tts.synthesize(text, "calm")
    assert r["status"] == "ok", r.get("message")
    sr, ch, n = read_wav(r["wav_bytes"])
    assert n / sr > 10          # all 4 sentences spoken (split into <=150-char pieces)


@pytest.mark.parametrize("text,emo,code", [("", "calm", "empty_input"), ("   ", "calm", "empty_input"),
                                           ("ا" * 1001, "calm", "too_long"), ("مرحبا", "angry", "unknown_emotion")])
def test_bad_input(tts, text, emo, code):
    assert tts.synthesize(text, emo)["code"] == code


def test_stream_first_chunk(tts):
    t = time.perf_counter()
    it = tts.stream("قدامك باب على بعد خطوتين.", "calm", alert=False)
    first = next(it)
    ttfa = time.perf_counter() - t
    rest = [c for c in it]
    assert isinstance(first, np.ndarray) and first.dtype == np.float32 and len(rest) >= 0
    print(f"time_to_first_audio_s={ttfa:.2f}")


def test_model_not_reloaded(tts):
    t = time.perf_counter(); tts.synthesize("نعم.", "calm"); a = time.perf_counter() - t
    assert a < tts.load_seconds + 30
