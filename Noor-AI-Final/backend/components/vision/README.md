# Noor AI — computer vision, integration package v1.0

**Owner:** Zahraa Altekreeti (vision module, trained YOLOE-26n detector). **v1.0 fixes + service layer:** independent testing, 10–13 Dec 2026.
**Status:** ready for integration (object detection, scene description, find object, colour, OCR). Distances and obstacle hints are **not
safety-validated** — see `LIMITATIONS.md`.

## Contents
| Path | What |
|---|---|
| `vision_service.py` | **entry point** `VisionService` — `detect()`, `analyze(intent)`, `info()` |
| `noor_vision.py` | owner's vision module (6 intents) with the v1.0 fixes |
| `vision_api.py` | owner's standalone FastAPI app (optional, unchanged) |
| `frame_tracker.py` | multi-frame tracker (v1.0 fix) — used by the live assistant (orchestration package) |
| `models/` | `noor_yoloe26n.pt` (trained, 5.5 MB), `yoloe-26n-seg.pt` (open-vocabulary, 11.7 MB), `noor_classes.json`; add `mobileclip2_b.ts` |
| `tests/test_v1.py`, `smoke_test.py` | real-model tests |
| `patches/` | diffs against the owner's originals |

## Required large asset (not in the ZIP)
`models/mobileclip2_b.ts` (≈ 254 MB, YOLOE text encoder). Copy it from the original project folder
(`drive-download-…/mobileclip2_b.ts`, it was downloaded there by ultralytics) or let ultralytics download it on the first start (internet).
SHA-256 35d7f213…6982f (full value in `MODEL_ASSETS.md`, measured on the test laptop).

## Python / hardware
Python 3.12 (verified 3.12.10, Windows). CPU works for detection; GPU (CUDA) recommended for depth/BLIP/OCR. See the report for timings.

## Setup
```bash
python -m venv .venv && .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu        # or cu126 on NVIDIA
pip install -r requirements.txt pytest
copy <original project>\mobileclip2_b.ts models\
python smoke_test.py
python -m pytest -v -rs tests
```

## Use (FastAPI backend)
```python
from vision_service import VisionService
vs = VisionService("path/to/package/models", device="auto", enable_depth=False, enable_blip=False)   # once, at start-up
result = vs.analyze(image_bytes, intent="describe_scene")      # or find_object {"object":"door"}, check_color, read_text,
                                                               #    check_distance, check_obstacles
boxes  = vs.detect(image_bytes)
```
Run calls in a thread (`await asyncio.to_thread(vs.analyze, data, "describe_scene")`); the service serialises model access with a lock.

### Output conventions
- `bbox`: `[x1, y1, x2, y2]` in pixels of the decoded image, origin top-left (`bbox_format: "xyxy_pixels_top_left_origin"`).
- `confidence`: detector score 0–1 (per-class thresholds from `noor_classes.json`).
- `direction`: `left | slight_left | center | slight_right | right` (5 zones of the image width); `direction_ar` Arabic.
- `proximity`: `very_close | close | far` (box/depth heuristic, uncalibrated). `distance_m` is always `null` in public output.
- `answer_ar`: Arabic sentence for TTS. Errors: `{"status":"error","code":"empty_input|decode_failed|too_large|invalid_dimensions|unsupported_intent|inference_failed"}`.

### Mapping to Noor endpoints (existing schemas were not available)
- `POST /api/vision/analyze`: image (+ optional intent/entities) → `vs.analyze(...)`; map `objects`, `answer_ar`, `text`.
- `POST /api/assistant/ask` (vision part): STT/intent gives `intent` + `entities` → `vs.analyze(image, intent, entities)` → `answer_ar`
  (or pass the JSON to `hybrid_responder` from the orchestration package).
- Optional: run Gentle Camera Guide v0.3.0 on the same frame and attach its advisory; never block detection on it.
