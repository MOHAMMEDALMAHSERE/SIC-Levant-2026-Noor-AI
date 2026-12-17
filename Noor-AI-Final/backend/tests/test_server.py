"""Production single-origin server (app.server) — exercised in mock mode, no models needed."""
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.server import create_server_app


@pytest.fixture
def build(tmp_path):
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text('<html lang="ar">Noor</html>', encoding="utf-8")
    (tmp_path / "assets" / "index-12345678.js").write_text("export {}", encoding="utf-8")
    (tmp_path / "assets" / "index-12345678.css").write_text("body {}", encoding="utf-8")
    return tmp_path


def client(build, monkeypatch, **env):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    app = create_server_app(build, Settings(mode="mock", origins=(), upload_seconds=30))
    return TestClient(app, base_url="http://127.0.0.1:8000")


def test_pages_security_headers_and_api(build, monkeypatch):
    with client(build, monkeypatch) as c:
        r = c.get("/assistant")
        assert r.status_code == 200 and "Noor" in r.text
        assert "frame-ancestors 'none'" in r.headers["content-security-policy"]
        assert r.headers["x-content-type-options"] == "nosniff"
        assert c.get("/api/health").json()["data"]["status"] == "ok"
        assert c.get("/api/ready").status_code == 503          # mock mode is never "ready"
        for path in ("/docs", "/openapi.json", "/components/x", "/workers/common.py", "/.env"):
            assert c.get(path, headers={"Accept": "text/html"}).status_code == 404


def test_cross_origin_post_rejected_same_origin_allowed(build, monkeypatch):
    with client(build, monkeypatch) as c:
        bad = c.post("/api/sign/lookup", json={"text": "تلفزيون", "sign_language_id": "asl"},
                     headers={"Origin": "https://evil.example"})
        assert bad.status_code == 403
        ok = c.post("/api/sign/lookup", json={"text": "تلفزيون", "sign_language_id": "asl"},
                    headers={"Origin": "http://127.0.0.1:8000"})
        assert ok.status_code == 200


def test_unknown_host_rejected_and_public_origin_configurable(build, monkeypatch):
    with client(build, monkeypatch, NOOR_ALLOWED_HOSTS="noor.example.org",
                NOOR_PUBLIC_ORIGINS="https://noor.example.org") as c:
        assert c.get("/", headers={"Host": "127.0.0.1:8000"}).status_code == 400
        h = {"Host": "noor.example.org", "Origin": "https://noor.example.org"}
        r = c.post("/api/sign/lookup", json={"text": "تلفزيون", "sign_language_id": "asl"}, headers=h)
        assert r.status_code == 200
        h["Origin"] = "https://other.example.org"
        assert c.post("/api/sign/lookup", json={"text": "x", "sign_language_id": "asl"}, headers=h).status_code == 403


def test_rate_limit(build, monkeypatch):
    with client(build, monkeypatch, NOOR_POSTS_PER_MINUTE="2") as c:
        codes = [c.post("/api/sign/lookup", json={"text": "تلفزيون", "sign_language_id": "asl"}).status_code
                 for _ in range(3)]
        assert codes == [200, 200, 429]


def test_cloudflare_quick_tunnel_host(build, monkeypatch):
    """START_NOOR_ONLINE serves through a temporary https://*.trycloudflare.com link."""
    with client(build, monkeypatch, NOOR_ALLOWED_HOSTS="127.0.0.1,localhost,*.trycloudflare.com") as c:
        host = "noor-test-abc.trycloudflare.com"
        assert c.get("/", headers={"Host": host}).status_code == 200
        ok = c.post("/api/sign/lookup", json={"text": "تلفزيون", "sign_language_id": "asl"},
                    headers={"Host": host, "Origin": f"https://{host}"})
        assert ok.status_code == 200
        bad = c.post("/api/sign/lookup", json={"text": "تلفزيون", "sign_language_id": "asl"},
                     headers={"Host": host, "Origin": "https://evil.trycloudflare.com"})
        assert bad.status_code == 403
        assert c.get("/", headers={"Host": "evil.example.com"}).status_code == 400


def test_wildcard_https_origin_for_tunnels(build, monkeypatch):
    """Tunnels such as localhost.run give https://<random>.lhr.life; allowed via NOOR_PUBLIC_ORIGINS wildcard."""
    with client(build, monkeypatch, NOOR_ALLOWED_HOSTS="127.0.0.1,*.lhr.life",
                NOOR_PUBLIC_ORIGINS="https://*.lhr.life") as c:
        host = "abc123.lhr.life"
        ok = c.post("/api/sign/lookup", json={"text": "تلفزيون", "sign_language_id": "asl"},
                    headers={"Host": host, "Origin": f"https://{host}"})
        assert ok.status_code == 200
        other = c.post("/api/sign/lookup", json={"text": "تلفزيون", "sign_language_id": "asl"},
                       headers={"Host": host, "Origin": "https://evil.lhr.life"})
        assert other.status_code == 403
