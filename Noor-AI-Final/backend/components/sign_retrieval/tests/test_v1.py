"""Eman Sawalha sign retrieval v1.0 — tests with the REAL sentence-transformer model (no mocks).
Run from the package root:  python -m pytest -v tests
The model must be available (first run downloads ~470 MB; afterwards set HF_HUB_OFFLINE=1)."""
import json
import shutil
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "evaluation"))

import sign_lookup as SL  # noqa: E402  (loads the model once)
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
import sign_router as SR  # noqa: E402

DATA = json.loads((ROOT / "tests/data/functional_queries_12dec_patched.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def client():
    app = FastAPI()
    app.include_router(SR.router)
    SR.mount_sign_videos(app)
    return TestClient(app)


# ---------------------------------------------------------------- retrieval quality / regressions
@pytest.mark.parametrize("text,expected", [
    ("ماء", ["water"]), ("الماء", ["water"]), ("بالسيارة", ["car"]), ("للبيت", ["home"]),
    ("شكرا", ["thankyou"]), ("غدا", ["tomorrow"]), ("مـــاء", ["water"]), ("ُشْكًرا", ["thankyou"]),
    ("أريد تناول المثلجات", ["food", "ice-cream"]),
])
def test_fixed_arabic_forms(text, expected):
    r = SL.lookup_signs(text)
    assert r["sign_ids"] == expected and r["status"] == "success"


def test_missing_units_fixed():
    r = SL.lookup_signs("وين السيارة؟")
    assert r["status"] == "success" and r["missing_units"] == []
    r = SL.lookup_signs("ماء ماء ماء")
    assert r["status"] == "success" and r["missing_units"] == []


def test_unsupported_and_english_not_found():
    for t in ("مستشفى", "hello", "123"):
        r = SL.lookup_signs(t)
        assert r["status"] == "not_found" and r["sign_ids"] == []


def test_same_results_as_verified_12dec_patch():
    """Batched semantic encoding (v1.0) must not change any result of the 12 Dec verified patch."""
    diffs = []
    for q in DATA:
        if "edge" in q["category"].lower() and q["text"].startswith("ماء ماء"):
            continue   # stored text is a 56-char preview of a 1,200-char input; not comparable
        r = SL.lookup_signs(q["text"])
        if (r["sign_ids"], r["status"], r["missing_units"]) != (q["patched_sign_ids"], q["patched_status"], q["patched_missing_units"]):
            diffs.append((q["text"][:40], r["sign_ids"], q["patched_sign_ids"]))
    assert diffs == []


def test_batched_equals_per_phrase_semantic_search():
    phrases = SL.generate_candidate_phrases("أحتاج حجز رحلة جوية إلى المدينة غدا مع أبي")
    batched = SL._top2_batched(phrases)
    for p, b in zip(phrases, batched):
        ref = SL.semantic_search(p, threshold=0.0, max_results=2)
        assert [(x["sign_id"], x["similarity"]) for x in b] == [(x["sign_id"], x["similarity"]) for x in ref]


def test_matched_dictionary_phrase_filled():
    r = SL.lookup_signs("أحتاج حجز رحلة جوية")      # airplane via the semantic layer (12 Dec run)
    sem = [p for p in r["analysis"]["recognized_phrases"] if p.get("match_type") == "semantic"]
    assert sem and all(p.get("matched_dictionary_phrase") for p in sem)


def test_evaluation_rerun_matches_verified_patch():
    cases = json.loads((ROOT / "evaluation/evaluation_cases.json").read_text(encoding="utf-8"))
    cases = cases if isinstance(cases, list) else cases.get("cases", cases)
    tp = fp = fn = 0
    for c in cases:
        exp = set(c.get("expected_sign_ids") or c.get("expected") or [])
        got = set(SL.lookup_signs(c["text"])["sign_ids"])
        tp += len(exp & got); fp += len(got - exp); fn += len(exp - got)
    p, r = tp / (tp + fp), tp / (tp + fn)
    f1 = 2 * p * r / (p + r)
    assert (tp, fp, fn) == (50, 8, 12), (tp, fp, fn)
    assert abs(f1 - 0.8333) < 1e-3


# ---------------------------------------------------------------- performance
def test_long_input_fast_enough():
    text = ("أريد أن أشرب الماء وآكل تفاحة ثم أذهب إلى البيت بالسيارة مع أبي وأمي " * 5)[:300]
    t = time.perf_counter(); SL.lookup_signs(text); dt = time.perf_counter() - t
    assert dt < 3.0, dt   # 12 Dec original: ~12 s for 300 words; v1.0 caps at 300 chars and batches


# ---------------------------------------------------------------- videos
def test_all_videos_valid_and_faststart():
    vids = sorted((ROOT / "backend/videos").glob("*.mp4"))
    assert len(vids) == 203
    for v in vids:
        assert SL._video_is_valid(v), v.name
        head = v.read_bytes()[:4096 * 16]
        assert b"moov" in head, f"{v.name} not faststart"


def test_corrupted_video_reported_missing(tmp_path, monkeypatch):
    good = ROOT / "backend/videos/apple.mp4"
    bad = tmp_path / "apple.mp4"
    bad.write_bytes(good.read_bytes()[: good.stat().st_size // 2])
    assert SL._video_is_valid(good) and not SL._video_is_valid(bad)


def test_sqlite_connection_closed(tmp_path, monkeypatch):
    db = tmp_path / "signs.db"
    shutil.copy(ROOT / "backend/signs.db", db)
    monkeypatch.setattr(SL, "DB_PATH", db)
    SL.get_video_paths(["water"])
    db.unlink()          # fails on Windows if a handle is left open (E13)
    assert not db.exists()


# ---------------------------------------------------------------- API adapter
def test_api_success_relative_url(client):
    r = client.post("/api/sign/lookup", json={"text": "أريد الماء"})
    body = r.json()
    assert r.status_code == 200 and body["status"] == "success"
    assert body["videos"] == [{"sign_id": "water", "url": "/sign-videos/water.mp4"}]


def test_api_url_works_behind_https_proxy(client):
    r = client.post("/api/sign/lookup", json={"text": "ماء"}, headers={"X-Forwarded-Proto": "https"})
    assert not r.json()["videos"][0]["url"].startswith("http://")


def test_video_served_with_range(client):
    r = client.get("/sign-videos/water.mp4", headers={"Range": "bytes=0-99"})
    assert r.status_code == 206 and r.headers["content-type"] == "video/mp4" and len(r.content) == 100


@pytest.mark.parametrize("payload,code", [({"text": "   "}, 422), ({"text": ""}, 422), ({}, 422),
                                           ({"text": "ب" * (SR.MAX_CHARS + 1)}, 422)])
def test_api_rejects_bad_input(client, payload, code):
    assert client.post("/api/sign/lookup", json=payload).status_code == code


def test_api_not_found(client):
    body = client.post("/api/sign/lookup", json={"text": "مستشفى"}).json()
    assert body["status"] == "not_found" and body["videos"] == []
