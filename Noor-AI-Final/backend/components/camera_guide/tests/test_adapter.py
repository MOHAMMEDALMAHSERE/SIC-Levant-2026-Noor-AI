"""FastAPI adapter integration tests with the REAL checkpoint (no mocked inference)."""
import io
import os
from pathlib import Path

import pytest
from PIL import Image, ImageEnhance

fastapi = pytest.importorskip("fastapi")
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from gentle_camera_guide import fastapi_adapter as A  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODEL = Path(os.environ.get("GCG_MODEL_DIR", ROOT / "model"))
DATA = Path(__file__).parent / "data"


def png(img):
    b = io.BytesIO(); img.save(b, "PNG"); return b.getvalue()


@pytest.fixture(scope="module")
def client():
    app = FastAPI()
    app.include_router(A.build_router())
    assert A.init_guide(str(MODEL), device="cpu") is True
    yield TestClient(app)
    A.set_guide(None)


def test_health(client):
    r = client.get("/api/vision/quality/health")
    assert r.status_code == 200 and r.json()["available"] is True


def test_upload_usable(client):
    data = png(Image.open(DATA / "coffee.png").convert("RGB"))
    r = client.post("/api/vision/quality", files={"image": ("frame.png", data, "image/png")})
    body = r.json()
    assert r.status_code == 200 and body["status"] == "classified" and body["label"] == "usable"
    assert body["model_version"] == "0.3.0" and "advice" in body


def test_upload_dark(client):
    img = ImageEnhance.Brightness(Image.open(DATA / "coffee.png").convert("RGB")).enhance(0.1)
    r = client.post("/api/vision/quality", files={"image": ("f.png", png(img), "image/png")})
    assert r.json()["label"] == "too_dark"


def test_corrupt_upload_422(client):
    r = client.post("/api/vision/quality", files={"image": ("f.jpg", b"garbage", "image/jpeg")})
    assert r.status_code == 422 and r.json()["detail"] == "decode_failed"


def test_oversize_upload_413(client):
    r = client.post("/api/vision/quality", files={"image": ("f.jpg", b"0" * (11 * 1024 * 1024), "image/jpeg")})
    assert r.status_code == 413


def test_missing_file_field_422(client):
    assert client.post("/api/vision/quality").status_code == 422


def test_advisory_helper_never_raises(client):
    assert A.advisory_for_bytes(b"garbage")["status"] == "error"
    assert A.advisory_for_bytes(png(Image.open(DATA / "coffee.png").convert("RGB")))["status"] == "classified"


def test_unavailable_guide_503_and_none(tmp_path):
    app = FastAPI(); app.include_router(A.build_router())
    assert A.init_guide(str(tmp_path)) is False  # missing checkpoint -> unavailable, no crash
    c = TestClient(app)
    assert c.get("/api/vision/quality/health").json() == {"available": False, "model_version": "0.3.0",
                                                          "device": None, "error": "checkpoint_missing"}
    assert c.post("/api/vision/quality", files={"image": ("f.png", b"x", "image/png")}).status_code == 503
    assert A.advisory_for_bytes(b"x") is None
