# Noor AI — Arabic text-to-sign retrieval, integration package v1.0

**Owner:** Eman Sawalha (original component). **v1.0 fixes:** independent testing, 13 Dec 2026 (see `CHANGELOG.md`, `patches/`).
**Status:** ready for integration as an *Arabic text → isolated sign-video lookup* (not sign-language translation). See `LIMITATIONS.md`.

## Contents
| Path | What |
|---|---|
| `backend/sign_lookup.py` | `lookup_signs(text) -> dict` (exact + semantic retrieval, video validation) |
| `backend/concepts.py` | Arabic normalisation + keyword matching |
| `backend/sign_router.py` | FastAPI router `POST /api/sign/lookup` + `mount_sign_videos(app)` |
| `backend/signs_template.json`, `backend/signs.db` | dictionary (203 signs, 902 phrases) and video paths |
| `backend/videos/` | 203 MP4 clips (H.264, web-optimised `+faststart`) |
| `tests/test_v1.py` | real-model tests; `smoke_test.py` quick check |
| `evaluation/` | owner's 40-case evaluation (unchanged) |
| `frontend/SignLookup.jsx` | owner's React component (unchanged) |

## Python / hardware
Python 3.12 (verified 3.12.10 Windows; 3.13 Linux). CPU only; ~0.7 GB RAM per process; ~470 MB model cache.

## Setup
```bash
python -m venv .venv && .venv\Scripts\activate          # Linux: source .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r backend/requirements.txt pytest httpx
python smoke_test.py        # first run downloads the model (~470 MB)
set HF_HUB_OFFLINE=1        # afterwards: offline (Linux: export HF_HUB_OFFLINE=1)
python -m pytest -v tests
```

## Use in Noor's FastAPI backend
```python
import sys; sys.path.insert(0, "path/to/package/backend")   # or copy backend/ as a package
from sign_router import router as sign_router, mount_sign_videos
app.include_router(sign_router)      # POST /api/sign/lookup
mount_sign_videos(app)               # GET /sign-videos/<file>.mp4  (HTTP Range)
```
Import once at start-up (the model loads at import, ~5 s). Settings (environment variables):
`SIGN_LOOKUP_MAX_CHARS` (300), `SIGN_VIDEO_URL_MODE` (`relative`|`absolute`), `SIGN_VIDEO_URL_PREFIX` (`/sign-videos`),
`SIGN_EMBED_MODEL` (model name or local folder), `HF_HUB_OFFLINE=1`.

### Request / response (actual output)
`POST /api/sign/lookup {"text": "أريد الماء"}` →
```json
{"status": "success", "sign_ids": ["water"], "videos": [{"sign_id": "water", "url": "/sign-videos/water.mp4"}],
 "missing_units": [], "missing_videos": [], "analysis": {...}}
```
`status`: `success` (all words covered) · `partial` (some words unrecognised → `missing_units`) · `not_found`.
Errors: 422 blank / too long / not JSON; 500 internal (no details leaked). A clip that fails validation is listed in `missing_videos`.

If Noor's existing `/api/sign/lookup` schema differs, call `lookup_signs(text)` directly and map:
`sign_ids` (ordered), `video_paths[].video_path` (local file) → URL, `missing_units`, `status`.

## Measured (laptop i5-10500H, CPU) — see the fixes report for the v1.0 run
Model load ~5 s (cached); single word ~7 ms; sentence ~110 ms median; 300-char input: see report.
