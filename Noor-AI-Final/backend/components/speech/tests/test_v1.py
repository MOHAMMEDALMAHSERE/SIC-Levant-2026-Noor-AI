"""Mohammad Saleh STT + intent v1.0 — REAL Faster-Whisper and e5/SVM tests (no mocks).
Audio samples in tests/data are SYNTHETIC (XTTS voice), not human recordings.
Run from the package root:  python -m pytest -v -rs tests"""
import io, json, os, sys, wave
from pathlib import Path
import numpy as np
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "tests" / "data"
IDX = json.loads((DATA / "index.json").read_text(encoding="utf-8"))


def wav_bytes(x, sr=16000):
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    return b.getvalue()


@pytest.fixture(scope="module")
def stt():
    from stt_service import SpeechToText
    return SpeechToText(device=os.environ.get("NOOR_TEST_DEVICE", "auto"))


@pytest.fixture(scope="module")
def nlu():
    from stt_service import IntentService
    return IntentService(ROOT / "models", allow_training=False)


# ---------------------------------------------------------------- STT
def test_transcribes_arabic_samples(stt):
    ok = 0
    for it in IDX:
        r = stt.transcribe((DATA / Path(it["audio"]).name).read_bytes())
        assert r["status"] == "transcribed" and 0 <= r["confidence"] <= 1
        assert any("؀" <= c <= "ۿ" for c in r["text"])
        ok += sum(w in r["text"] for w in ("درج", "قدامك", "باب", "خبز", "الطريق")) > 0
    assert ok >= 3


@pytest.mark.parametrize("data,code", [(b"", "empty_input"), (b"not audio" * 50, "decode_failed"), (123, "invalid_input")])
def test_bad_input(stt, data, code):
    assert stt.transcribe(data)["code"] == code


def test_silence_is_no_speech(stt):
    r = stt.transcribe(wav_bytes(np.zeros(32000)))
    assert r["status"] == "no_speech" and r["text"] == ""


def test_too_short(stt):
    assert stt.transcribe(wav_bytes(np.zeros(1600) + 0.01))["status"] == "no_speech"


def test_too_long(stt):
    assert stt.transcribe(wav_bytes(np.random.default_rng(0).normal(0, 0.05, 16000 * 31)))["code"] == "too_long"


def test_numpy_input(stt):
    a = stt._decode((DATA / "warning.wav").read_bytes())      # float32 16 kHz array
    assert stt.transcribe(a)["status"] == "transcribed"


def test_info_reports_device(stt):
    i = stt.info()
    assert i["device"] in ("cpu", "cuda") and i["model"] and i["compute_type"]


# ---------------------------------------------------------------- intent
def test_intent_loaded_without_retraining(nlu):
    assert nlu.trained_now is False


@pytest.mark.parametrize("text,intent", [("شو قدامي؟", "describe_scene"), ("وين الكرسي؟", "find_object"),
                                         ("اقرأ النص", "read_text"), ("ما لون هذا", "check_color")])
def test_intents(nlu, text, intent):
    r = nlu.predict(text)
    assert r["status"] == "ok" and (r["intent"] == intent or r.get("raw_intent") == intent), r


def test_entity_extracted(nlu):
    r = nlu.predict("وين الكرسي؟")
    assert r["entities"].get("object") == "chair"


def test_emergency_fast_path(nlu):
    r = nlu.predict("قف")
    assert r["is_emergency"] is True


@pytest.mark.parametrize("text,code", [("", "empty_input"), ("   ", "empty_input"), ("ا" * 600, "too_long")])
def test_intent_bad_input(nlu, text, code):
    assert nlu.predict(text)["code"] == code


def test_masker_matches_training(nlu):
    clf = nlu.pipe.intent
    assert clf.masker is not None and nlu.pipe.entities.mask("وين الكرسي") != "وين الكرسي"
