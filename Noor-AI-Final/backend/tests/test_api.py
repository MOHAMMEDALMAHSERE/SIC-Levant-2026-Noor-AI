from io import BytesIO
from pathlib import Path
import wave

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import schemas as s
from app.adapters import Entry, Registry, sign_adapter, vision_adapter
from app.config import ROOT, Settings
from app.main import create_app
from app.mocks import demo_tone, mock_registry


@pytest.fixture
def client():
    with TestClient(create_app(Settings(mode="mock"))) as c:
        yield c


def image_file(fmt="PNG"):
    buf = BytesIO()
    Image.new("RGB", (32, 24), "white").save(buf, fmt)
    return ("photo.png", buf.getvalue(), "image/png") if fmt == "PNG" else ("photo.jpg", buf.getvalue(), "image/jpeg")


def audio_file(data=None):
    return ("command.wav", demo_tone() if data is None else data, "audio/wav")


def sign_file():
    return ("../../private.mp4", (ROOT / "assets/demo.mp4").read_bytes(), "video/mp4")


def assert_problem(r, status, code):
    assert r.status_code == status, r.content
    body = r.json()
    assert body["request_id"] and body["contract_version"] == "0.2"
    assert body["error"]["code"] == code and isinstance(body["error"]["retryable"], bool)
    assert "Traceback" not in r.text


def test_routes_health_modes(client):
    assert set(client.get("/openapi.json").json()["paths"]) == {
        "/api/sign/recognize", "/api/sign/lookup", "/api/speech/transcribe", "/api/intent/predict",
        "/api/vision/analyze", "/api/speech/synthesize", "/api/assistant/ask", "/api/health", "/api/ready"}
    report = client.get("/api/health").json()
    assert report["meta"]["execution"] == "system"
    assert report["data"]["models_ready"] is False
    assert {c["status"] for c in report["data"]["components"]} == {"mock"}
    assert len(report["data"]["components"]) == 7
    assert client.get("/api/ready").status_code == 503       # mocks are never "ready"
    with TestClient(create_app(Settings(mode="model", enabled=()))) as real:
        assert {c["status"] for c in real.get("/api/health").json()["data"]["components"]} == {"unavailable"}
        assert_problem(real.post("/api/intent/predict", json={"text": "صف الصورة"}), 503, "MODEL_UNAVAILABLE")
        assert_problem(real.post("/api/intent/predict", json={"text": "صف الصورة"},
                                 headers={"X-Noor-Mock-Scenario": "default"}), 422, "INVALID_INPUT")
    assert_problem(client.get("/api/health?q=1"), 400, "INVALID_INPUT")
    assert_problem(client.request("GET", "/api/health", content=b"x"), 400, "INVALID_INPUT")


@pytest.mark.parametrize("body", [{}, {"text": True}, {"text": 4}, {"text": " "},
                                   {"text": "x", "extra": 2}, {"text": "x"*501}, {"text": "x", "language": None}])
def test_strict_json(client, body):
    assert_problem(client.post("/api/intent/predict", json=body), 422, "INVALID_INPUT")


def test_transport_errors(client):
    assert_problem(client.post("/api/intent/predict", content="{", headers={"Content-Type": "application/json"}),
                   400, "INVALID_INPUT")
    assert_problem(client.post("/api/intent/predict", data={"text": "test"}), 415, "UNSUPPORTED_FORMAT")
    assert_problem(client.post("/api/intent/predict", json={"text": "x", "language": "en"}), 422, "UNSUPPORTED_LANGUAGE")
    assert_problem(client.post("/api/sign/lookup", json={"text": "x", "sign_language_id": "other"}), 422, "UNSUPPORTED_LANGUAGE")
    assert_problem(client.post("/api/assistant/ask", files=[("text",(None,"a")), ("text",(None,"b"))]), 400, "INVALID_INPUT")
    assert_problem(client.post("/api/assistant/ask", files={"audio": audio_file(), "text": (None,"x")}), 400, "INVALID_INPUT")
    assert_problem(client.post("/api/assistant/ask", files={"image": image_file()}), 400, "INVALID_INPUT")
    assert_problem(client.post("/api/assistant/ask", files={"text": (None,"x"), "surprise": (None,"y")}), 422, "INVALID_INPUT")


def test_limits_and_privacy():
    with TestClient(create_app(Settings(image_limit=16))) as c:
        assert_problem(c.post("/api/vision/analyze", files={"image": image_file()}), 413, "PAYLOAD_TOO_LARGE")
        r = c.post("/api/intent/predict", json={"text": "private"*12000})
        assert_problem(r, 413, "PAYLOAD_TOO_LARGE")
        assert "private" not in r.text
        assert r.headers["cache-control"] == "no-store"


@pytest.mark.parametrize("scenario,status", [("default","recognized"),("sign-unknown","unknown"),("sign-failure","error")])
def test_sign_scoped_paths(tmp_path, scenario, status):
    config = Settings(work_dir=tmp_path)
    if not config.ffmpeg:
        pytest.skip("FFmpeg executable required for video decoding")
    with TestClient(create_app(config)) as c:
        r = c.post("/api/sign/recognize", files={"video": sign_file()}, data={"sign_language_id": "asl"},
                   headers={"X-Noor-Mock-Scenario": scenario})
        if status == "error":
            assert_problem(r, 500, "INFERENCE_FAILED")
        else:
            data = r.json()["data"]
            assert data["status"] == status and data["sign_language_id"] == "asl"
            assert data["prediction"]["label_id"] == "tv" if status == "recognized" else data["prediction"] is None
        assert list(tmp_path.iterdir()) == []


def test_invalid_media(client):
    assert_problem(client.post("/api/sign/recognize", files={"video": ("x.mp4",b"bad","video/mp4")},
                               data={"sign_language_id": "asl"}), 422, "INVALID_INPUT")
    assert_problem(client.post("/api/vision/analyze", files={"image": ("x.png", b"bad", "image/png")}), 422, "INVALID_INPUT")
    assert_problem(client.post("/api/vision/analyze", files={"image": ("x.jpg", image_file()[1], "image/jpeg")}), 415, "UNSUPPORTED_FORMAT")
    assert_problem(client.post("/api/speech/transcribe", files={"audio": audio_file(b"not a recording")}), 422, "INVALID_INPUT")
    assert_problem(client.post("/api/speech/transcribe", files={"audio": audio_file()}, data={"dialect_hint":"Lebanese"}), 422, "UNSUPPORTED_LANGUAGE")


@pytest.mark.parametrize("text,status,reason", [("تلفزيون","complete",None), ("تلفزيون نص","partial","unsupported_sign"),
    ("نص","unsupported","unsupported_sign"), ("مقطع","unsupported","asset_unavailable")])
def test_lookup(client, text, status, reason):
    r = client.post("/api/sign/lookup", json={"text": text,"sign_language_id":"asl"})
    assert r.status_code == 200
    result = r.json()
    assert result["meta"]["execution"] == "mock" and result["data"]["status"] == status
    if reason:
        assert result["data"]["missing_units"][0]["reason"] == reason
        assert result["warnings"][0]["code"] == "UNSUPPORTED_SIGN"
    if result["data"]["items"]:
        clip = client.get(result["data"]["items"][0]["asset_url"])
        assert clip.status_code == 200 and clip.headers["content-type"] == "video/mp4" and clip.content[4:8] == b"ftyp"


@pytest.mark.parametrize("scenario,status", [("default","transcribed"), ("stt-no-speech","no_speech"), ("stt-unclear","unintelligible")])
def test_stt(client, scenario, status):
    r = client.post("/api/speech/transcribe", files={"audio": audio_file()}, headers={"X-Noor-Mock-Scenario": scenario})
    assert r.json()["data"]["status"] == status
    assert (r.json()["data"]["text"] is None) == (status != "transcribed")


@pytest.mark.parametrize("text,status", [("شو قدامي؟","recognized"), ("مساعدة","needs_clarification"), ("طقس","unsupported")])
def test_intent(client, text, status):
    data = client.post("/api/intent/predict", json={"text":text}).json()["data"]
    assert data["status"] == status and data["parameters"] == {}


@pytest.mark.parametrize("fmt", ["PNG", "JPEG"])
def test_vision(client, fmt):
    r = client.post("/api/vision/analyze", files={"image": image_file(fmt)})
    assert r.json()["data"]["image"] == {"width":32, "height":24}
    assert r.json()["data"]["detections"][0]["label_id"] == "chair"
    empty = client.post("/api/vision/analyze", files={"image": image_file(fmt)}, headers={"X-Noor-Mock-Scenario":"vision-empty"})
    assert empty.json()["data"]["detections"] == []
    assert empty.json()["warnings"][0]["code"] == "NO_OBJECTS_DETECTED"


def test_assistant_orchestrates_audio_and_grounded_image(client):
    r = client.post("/api/assistant/ask", files={"audio": audio_file(), "image": image_file()})
    assert r.status_code == 200
    data = r.json()["data"]
    assert data["status"] == "completed" and data["transcript"] == data["input_text"] == "شو قدامي؟"
    assert [stage["status"] for stage in data["stages"]] == ["completed"]*3
    assert data["vision"]["detections"][0]["display_text"] in data["response_text"]
    empty = client.post("/api/assistant/ask", files={"text": (None,"صف الصورة"),"image": image_file()},
                        headers={"X-Noor-Mock-Scenario":"vision-empty"}).json()["data"]
    assert empty["vision"]["detections"] == [] and "كرسي" not in empty["response_text"]


@pytest.mark.parametrize("text,status,last_warning", [("صف الصورة","needs_clarification","MISSING_IMAGE"),
    ("مساعدة","needs_clarification","AMBIGUOUS_COMMAND"), ("طقس","unsupported","UNSUPPORTED_COMMAND")])
def test_assistant_clarification(client, text, status, last_warning):
    result = client.post("/api/assistant/ask", files={"text":(None,text)}).json()
    assert result["data"]["vision"] is None and result["data"]["status"] == status
    assert result["warnings"][-1]["code"] == last_warning


def test_partial_versus_technical_failure(client):
    r = client.post("/api/assistant/ask", files={"audio":audio_file(),"image":image_file()},
                    headers={"X-Noor-Mock-Scenario":"vision-unavailable"})
    data = r.json()["data"]
    assert r.status_code == 200 and data["status"] == "partial" and data["intent"] == "describe_scene"
    assert data["vision"] is None and data["stages"][-1]["error"]["code"] == "MODEL_UNAVAILABLE"
    assert_problem(client.post("/api/assistant/ask", files={"audio":audio_file()},
                               headers={"X-Noor-Mock-Scenario":"stt-failure"}),500,"INFERENCE_FAILED")


def test_tts_audio_and_errors(client):
    r = client.post("/api/speech/synthesize",json={"text":"مرحبا"})
    assert r.headers["content-type"] == "audio/wav" and r.headers["x-execution-mode"] == "mock"
    assert r.headers["x-contract-version"] == "0.2" and r.headers["x-request-id"]
    with wave.open(BytesIO(r.content)) as wav:
        assert wav.getnframes() > 0 and any(wav.readframes(wav.getnframes()))
    assert_problem(client.post("/api/speech/synthesize",json={"text":"مرحبا","output_format":"mp3"}),415,"UNSUPPORTED_FORMAT")
    assert_problem(client.post("/api/speech/synthesize",json={"text":"مرحبا"}, headers={"X-Noor-Mock-Scenario":"tts-failure"}),500,"INFERENCE_FAILED")


@pytest.mark.parametrize("raw", [
    {"detections": [{"id":"chair","box":[1,2,10,20]}],"image_size":[32,24]},
    {"detections": [{"id":"chair","box":[.8,.2,.1,.9]}],"image_size":[32,24]},
    {"detections": [{"id":"bogus","box":[0,0,1,1]}],"image_size":[32,24]},
    {"detections": [],"image_size":[24,32]}, {"detections": []},
    {"detections": [{"id":"chair","box":[0,0,1,1],"score":float("nan")}],"image_size":[32,24]}])
def test_bad_owner_shapes_are_integration_errors(raw):
    entries = {"vision": Entry(vision_adapter(lambda _image: raw), "model")}
    with TestClient(create_app(registry=Registry(entries))) as c:
        assert_problem(c.post("/api/vision/analyze", files={"image":image_file()}),500,"INVALID_MODEL_OUTPUT")


def test_owner_overlap_and_model_modes():
    boxes = [{"id": label,"box":[0.1,0.1,0.8,0.8]} for label in ["door","person"]]
    entries = mock_registry().entries.copy()
    entries["vision"] = Entry(vision_adapter(lambda im: {"image_size":list(im.size),"detections":boxes}), "model")
    with TestClient(create_app(registry=Registry(entries))) as c:
        r = c.post("/api/vision/analyze", files={"image":image_file()}).json()
        assert r["meta"]["execution"] == "model" and [d["label_id"] for d in r["data"]["detections"]] == ["door","person"]
        r = c.post("/api/assistant/ask", files={"image":image_file(),"text":(None,"صف الصورة")}).json()
        assert r["meta"]["execution"] == "mixed" and "باب" in r["data"]["response_text"]
        assert c.get("/api/health").json()["data"]["models_ready"] is False


def test_owner_errors_are_safe():
    def private_failure(_text):
        raise RuntimeError("SECRET_OWNER_PATH")
    entries = {"tts":Entry(lambda _text:b"bad"), "intent":Entry(private_failure)}
    with TestClient(create_app(registry=Registry(entries))) as c:
        assert_problem(c.post("/api/speech/synthesize",json={"text":"x"}),500,"INVALID_MODEL_OUTPUT")
        r = c.post("/api/intent/predict",json={"text":"x"})
        assert_problem(r,500,"INFERENCE_FAILED")
        assert "SECRET_OWNER_PATH" not in r.text


def test_sign_callable_stable_mapping():
    seen = []
    def owner(path):
        seen.append(path)
        return {"status":"recognized","label_id":"tv"}
    result = sign_adapter(owner, {"tv":"تلفزيون"})("test-path", "asl")
    assert seen == ["test-path"] and result.prediction.score is None
    assert s.SignResult.model_validate(result).prediction.display_text == "تلفزيون"


def test_local_cors(client):
    for origin, allowed in [("http://127.0.0.1:5173",True), ("http://127.0.0.1:4173",True), ("https://example.org",False)]:
        r = client.options("/api/assistant/ask", headers={"Origin":origin,"Access-Control-Request-Method":"POST"})
        assert (r.headers.get("access-control-allow-origin") == origin) == allowed

