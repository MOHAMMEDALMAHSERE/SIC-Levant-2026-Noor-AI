import asyncio
from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import MIB, ROOT, Settings
from app.demo import DemoBoundary, build_files, create_demo_app
from app.errors import ApiProblem
from app.main import create_app
from app.mocks import demo_tone
from app.transport import InferenceSlot, RequestBoundary


@pytest.fixture
def demo_build(tmp_path):
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text('<html lang="ar">Demo</html>', encoding="utf-8")
    (tmp_path / "assets" / "index-12345678.js").write_text("export {}", encoding="utf-8")
    (tmp_path / "assets" / "index-12345678.css").write_text("body {}", encoding="utf-8")
    return tmp_path


@pytest.fixture
def demo(demo_build):
    with TestClient(create_demo_app(demo_build), base_url="http://127.0.0.1:8000") as client:
        yield client


def test_pages_assets_and_api_are_separate(demo):
    for path in ("/", "/assistant", "/assistant/", "/text-to-sign", "/sign-to-text"):
        r = demo.get(path)
        assert r.status_code == 200 and "text/html" in r.headers["content-type"]
        assert r.headers["cache-control"] == "no-store"
        assert "connect-src 'self'" in r.headers["content-security-policy"]
        assert "camera=(self), microphone=(self)" in r.headers["permissions-policy"]
    assert demo.head("/assistant").content == b""
    assert "javascript" in demo.get("/assets/index-12345678.js").headers["content-type"]
    assert demo.get("/api/health").json()["data"]["status"] == "ok"
    assert demo.get("/unknown-page", headers={"Accept": "text/html"}).status_code == 404
    assert demo.post("/assistant").status_code == 405


@pytest.mark.parametrize("path", [
    "/api", "/api/missing", "/api/health/", "/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json",
    "/.env", "/.venv/pyvenv.cfg", "/src/main.tsx", "/backend/app/main.py", "/tests/test_api.py",
    "/docs/api-contracts-v0.1.md", "/Noor_AI_Project_Documentation.docx", "/package.json",
    "/assets/index-12345678.js.map", "/assets/.env", "/assets/%2e%2e%2f.env", "/.work/input.mp4",
    "/media/signs/../../app/main.py", "/media/signs/private.mp4", "/%2eenv", "/assets/C:%5cWindows%5cwin.ini",
])
def test_private_and_reserved_paths_never_fall_back(demo, path):
    r = demo.get(path, headers={"Accept": "text/html"})
    assert r.status_code == 404
    assert r.headers["content-type"] == "application/json"
    assert "Demo</html>" not in r.text


@pytest.mark.parametrize("relative", [".env", "source.ts", "assets/index-12345678.js.map", "assets/private.txt"])
def test_unexpected_build_files_fail_closed(demo_build, relative):
    (demo_build / relative).write_text("private", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Unexpected file"):
        build_files(demo_build)


def test_missing_build_fails_closed(tmp_path):
    with pytest.raises(RuntimeError, match="Build the frontend"):
        create_demo_app(tmp_path)


def test_demo_ignores_model_and_limit_environment(demo_build, monkeypatch):
    monkeypatch.setenv("NOOR_MODE", "model")
    monkeypatch.setenv("NOOR_IMAGE_BYTES", "999999999")
    with TestClient(create_demo_app(demo_build), base_url="http://localhost:8000") as c:
        assert {entry["status"] for entry in c.get("/api/health").json()["data"]["components"]} == {"mock"}
        r = c.post("/api/vision/analyze", content=b"x", headers={
            "content-type": "multipart/form-data; boundary=test", "content-length": str(6 * MIB + 1)})
        assert r.status_code == 413


def test_same_origin_and_tunnel_hosts_without_trusting_forwarded_headers(demo):
    data = {"text": "صف الصورة"}
    assert demo.post("/api/intent/predict", json=data, headers={"Origin": "http://127.0.0.1:8000"}).status_code == 200
    for origin in ("https://evil.example", "http://127.0.0.1:5173", "null"):
        r = demo.post("/api/intent/predict", json=data, headers={"Origin": origin})
        assert r.status_code == 403 and "access-control-allow-origin" not in r.headers
    assert demo.get("/", headers={"Host": "evil.example"}).status_code == 400
    for host in ("team.trycloudflare.com", "localhost:8000"):
        origin = "https://" + host if host.endswith(".com") else "http://" + host
        assert demo.post("/api/intent/predict", json=data, headers={"Host": host, "Origin": origin}).status_code == 200
    assert demo.post("/api/intent/predict", json=data, headers={
        "Origin": "https://evil.example", "X-Forwarded-Host": "evil.example"}).status_code == 403
    assert demo.post("/api/intent/predict", json=data, headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    assert demo.options("/api/intent/predict", headers={"Origin": "https://evil.example",
        "Access-Control-Request-Method": "POST"}).status_code == 400


def test_demo_all_mock_workflows_and_no_retained_uploads(demo):
    work = set(ROOT.joinpath(".work").rglob("input.mp4"))
    image = BytesIO()
    Image.new("RGB", (32, 24)).save(image, "PNG")
    png = ("private.png", image.getvalue(), "image/png")
    wav = ("private.wav", demo_tone(), "audio/wav")
    cases = [
        ("/api/sign/recognize", {"files": {"video": ("../../private.mp4", (ROOT / "assets/demo.mp4").read_bytes(), "video/mp4")}, "data": {"sign_language_id": "asl"}}),
        ("/api/sign/lookup", {"json": {"text": "تلفزيون", "sign_language_id": "asl"}}),
        ("/api/intent/predict", {"json": {"text": "صف الصورة"}}),
        ("/api/speech/transcribe", {"files": {"audio": wav}}),
        ("/api/vision/analyze", {"files": {"image": png}}),
        ("/api/assistant/ask", {"files": {"audio": wav, "image": png}}),
    ]
    for endpoint, kwargs in cases:
        r = demo.post(endpoint, **kwargs)
        assert r.status_code == 200, r.text
        assert r.json()["meta"]["execution"] == "mock"
        assert r.headers["cache-control"] == "no-store"
    audio = demo.post("/api/speech/synthesize", json={"text": "مرحبا"})
    assert audio.headers["x-execution-mode"] == "mock" and audio.content.startswith(b"RIFF")
    assert demo.get("/media/signs/demo.mp4", headers={"Range": "bytes=0-15"}).status_code == 206
    assert set(ROOT.joinpath(".work").rglob("input.mp4")) == work


def test_rate_budget_and_sanitized_unexpected_errors(demo_build, caplog):
    app = create_demo_app(demo_build)

    @app.post("/api/private-error")
    async def private_error():
        raise RuntimeError("SECRET_CONTENT_DO_NOT_LOG")

    with TestClient(app, base_url="http://127.0.0.1:8000") as c:
        r = c.post("/api/private-error")
        assert r.status_code == 500 and "SECRET_CONTENT" not in r.text
    assert "SECRET_CONTENT" not in caplog.text
    with TestClient(DemoBoundary(create_app(), requests_per_minute=2)) as c:
        for _ in range(2):
            assert c.post("/api/intent/predict", json={"text": "مساعدة"}).status_code == 200
        r = c.post("/api/intent/predict", json={"text": "مساعدة"})
        assert r.status_code == 429 and r.json()["error"]["code"] == "DEMO_RATE_LIMIT"


def test_upload_deadline_chunked_limit_disconnect_and_slot_release():
    async def exercise():
        called = []

        async def app(scope, receive, send):
            called.append(await receive())

        boundary = RequestBoundary(app, Settings(upload_seconds=.02))
        scope = {"type": "http", "path": "/api/intent/predict", "method": "POST",
                 "headers": [(b"content-type", b"application/json")], "query_string": b""}
        output = []

        async def send(event):
            output.append(event)

        async def slow():
            await asyncio.sleep(.1)
            return {"type": "http.request", "body": b"x", "more_body": True}

        await boundary(scope, slow, send)
        assert output[0]["status"] == 408 and not boundary.reading and not called
        output.clear()

        async def oversized():
            return {"type": "http.request", "body": b"x" * 65537, "more_body": True}

        await boundary(scope, oversized, send)
        assert output[0]["status"] == 413 and not boundary.reading and not called

        async def disconnected():
            return {"type": "http.disconnect"}

        await boundary(scope, disconnected, send)
        assert not boundary.reading

        async def valid():
            return {"type": "http.request", "body": b"{}", "more_body": False}

        await boundary(scope, valid, send)
        assert called[-1]["body"] == b"{}" and not boundary.reading

    asyncio.run(exercise())


def test_inference_timeout_keeps_capacity_until_worker_finishes():
    from threading import Event

    async def exercise():
        slot = InferenceSlot()
        release = Event()
        try:
            with pytest.raises(ApiProblem) as timed_out:
                await slot.run(lambda: release.wait(1), .01)
            assert timed_out.value.code == "INFERENCE_TIMEOUT"
            with pytest.raises(ApiProblem) as busy:
                await slot.run(lambda: None, 1)
            assert busy.value.code == "SERVER_BUSY"
        finally:
            release.set()
            await slot.active
        assert await slot.run(lambda: "ready", 1) == "ready"

    asyncio.run(exercise())
