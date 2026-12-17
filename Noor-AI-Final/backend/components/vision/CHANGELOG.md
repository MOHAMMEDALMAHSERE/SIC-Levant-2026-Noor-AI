# Changelog — Zahraa Altekreeti computer vision

Original: `drive-download-20261208T081632Z-1-001.zip` (noor_vision.py, vision_api.py, frame_tracker.py, noor_app.py,
noor_yoloe26n.pt, yoloe-26n-seg.pt, noor_classes.json, training notebook). Trained detector weights unchanged.

## v1.0-integration (13 Dec 2026) — independent fixes, NOT by the owner
| Change | File / function | Evidence |
|---|---|---|
| Tracker: one detection per track per frame (same-class objects no longer merge) | `frame_tracker.py` `FrameTracker.update()` | 10 Dec: bus.jpg 4 people → 1 track before, 4 after; v1.0 tests |
| First question on the first frame answers from that frame (raw detections) instead of "nothing" | `noor_app.py` `NoorAssistant.see()` (in the orchestration package) | 10 Dec: original 0 objects → fixed 8/8 questions answered |
| EasyOCR Arabic no longer reversed (`ocr_fix_rtl["easyocr"] = False`) | `noor_vision.py` `VisionConfig` | 10 Dec compare_ocr on sign; v1.0 test checks logical order |
| Exact distances not spoken by default (`expose_metric_distance=False`); JSON flags `metric_distance_validated: false` | `noor_vision.py` `_spoken_meters`, `_distance_phrase`, `check_distance`, `_finish` | v1.0 test (depth run) |
| Standalone service: validation (empty/garbage/oversize/dimensions), configurable heavy parts (depth/BLIP off by default), public JSON without metre values, documented box format | new `vision_service.py` | v1.0 tests |
| Paths relative to the package (`models/`), offline text encoder from `models/mobileclip2_b.ts` | `vision_service.py` | v1.0 laptop run |

Not changed: detector weights, class list/thresholds, intents, `vision_api.py` (still usable as a separate service).
