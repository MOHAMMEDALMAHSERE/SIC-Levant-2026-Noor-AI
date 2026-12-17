# Noor AI integration guide — Gentle Camera Guide v0.3.0

The guide is an **advisory** helper: it tells the user, gently, that a photo may be blurry or too
dark. It must never block object detection, scene description, OCR or any other Noor feature, and it
does not modify any teammate model.

## 1. Files to copy into the Noor backend
```
gentle_camera_guide/            # package (core.py, fastapi_adapter.py)
model/best.pt                   # unchanged v0.2.0 "partial/selected" checkpoint (6.2 MB)
model/classes.json              # ["usable","blurry","too_dark"]
model/preprocessing.json
model/decision.json             # v0.3.0 decision settings (temperature, thresholds)
model/SHA256SUMS.txt            # checked automatically at load
```
Runtime dependencies: `torch`, `torchvision` (architecture only, no download), `Pillow`, `numpy`;
the adapter also needs `fastapi` + `python-multipart` (already used by Noor). See `requirements.txt`.

## 2. Start-up (once per process)
```python
from contextlib import asynccontextmanager
from gentle_camera_guide.fastapi_adapter import build_router, init_guide

@asynccontextmanager
async def lifespan(app):
    init_guide("models/gentle_camera_guide", device="auto", threads=2)   # never raises
    yield

app = FastAPI(lifespan=lifespan)
app.include_router(build_router())
```
If loading fails (missing file, wrong checksum, no torch) `init_guide` returns `False`,
`GET /api/vision/quality/health` reports `available: false` with a code, and every other Noor
endpoint keeps working.

## 3. Endpoints added
| Method | Path | Purpose |
|---|---|---|
| POST | `/api/vision/quality` | multipart field `image` (JPEG/PNG/WebP/BMP/TIFF, ≤10 MB) → quality JSON |
| GET | `/api/vision/quality/health` | `{available, model_version, device, error}` |

HTTP mapping: 200 classified/uncertain · 413 too large · 422 corrupt/unsupported/too small/bad shape ·
503 guide unavailable · 500 internal inference failure (no internal details are returned).

## 4. Optional hook in the existing `POST /api/vision/analyze`
Do **not** replace the endpoint. After the detector has produced its result:
```python
from gentle_camera_guide.fastapi_adapter import advisory_for_bytes
...
result = run_existing_detector(image_bytes)          # unchanged
result["camera_quality"] = advisory_for_bytes(image_bytes)   # None if unavailable, never raises
return result
```
For lowest latency run it in a thread (`await asyncio.to_thread(advisory_for_bytes, data)`) in
parallel with the detector, and drop the advisory if it is not ready when the detector finishes.
`POST /api/assistant/ask` needs no change.

## 5. Response shape
```json
{"status":"classified","label":"blurry","confidence":0.96,
 "probabilities":{"usable":0.04,"blurry":0.96,"too_dark":0.0},
 "advice":{"en":"The picture may be blurry. Try holding the phone steady.","ar":"قد تكون الصورة غير واضحة. حاول تثبيت الهاتف."},
 "signals":{"brightness":147.5,"sharpness":16.3,"rule_label":"blurry","too_dark_vetoed":true},
 "calibrated":false,"model_version":"0.3.0"}
```
`status` is `classified`, `uncertain` (`label` is null, `suggested_label` given) or `error`
(`code` + safe `message`). Never treat an error or uncertain result as "usable" **or** as a reason to
refuse the photo.

## 6. Frontend / voice guidance (advisory UX)
- Speak the advice **after** the main answer (or as a short prefix), never instead of it:
  "Here is what I see: … . Note: the picture may be a bit dark."
- `usable` → say nothing extra (avoid noise). `uncertain` → say nothing, or at most a short optional hint.
- Offer two choices by voice/button: **"Take another photo"** and **"Continue anyway"**. Never force a retake.
- Rate-limit: at most one quality hint every ~5 s in live camera mode; do not repeat the same hint
  for consecutive frames.
- Do not show confidence numbers to the user. They are not calibrated probabilities.
- Keep wording gentle; use the Arabic strings provided (`advice.ar`) for Arabic users.

## 7. Operational notes
- CPU: ~10–25 ms per decoded frame on 2 threads (see the report for measured laptop numbers);
  model load ~1–3 s. GPU optional.
- Memory: ~6 MB weights + PyTorch runtime (~150–300 MB RSS in a fresh process).
- The guide never accepts file paths from clients, never downloads anything and keeps no images.
- Do not log image bytes. Logging `status`, `label`, timing is fine.
- Real-world accuracy is **unverified** (see `REAL_WORLD_VALIDATION_PROTOCOL.md`). Keep it
  advisory-only until that protocol has been run.
