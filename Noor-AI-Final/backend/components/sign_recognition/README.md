# Noor AI — isolated ASL sign recognition, integration package v1.0 (EXPERIMENTAL)

**Owner:** Mohammed Ali (model, checkpoint, preprocessing). **v1.0 adapter:** independent testing, 12–13 Dec 2026.
**Status:** real model, real inference verified; ready for **experimental, feature-flagged** integration. Not production-validated (see `LIMITATIONS.md`).

## Contents
| Path | What |
|---|---|
| `model/model.pt` | owner's trained Transformer (250 classes, 21.3 MB), unchanged |
| `model/holistic_landmarker.task` | MediaPipe Holistic landmark model (13.7 MB), unchanged |
| `model/labels_250_by_id.json` | class id → English gloss (`sign2idx` from the checkpoint) |
| `model/SHA256SUMS.txt` | checksums (verified by the tests) |
| `sign_recognition/sign_recognition_adapter.py` | `SignRecognizer` — the inference entry point |
| `sign_recognition/moali_model_verbatim.py` | owner's model + preprocessing code, copied verbatim from `live_inference.ipynb` |
| `tests/test_v1.py`, `smoke_test.py` | real-model tests (3 sample clips in `tests/data/`) |
| `tools/recognize_clips.py` | batch evaluation script used for the 203-clip test |

## Python / hardware
Python 3.12 (verified 3.12.10 Windows) or 3.13 (Linux). CPU works (≈ 3 s per 2-s clip on an i5-10500H; MediaPipe dominates);
GPU only speeds up the small model (≈ 14 ms either way). RAM ≈ 0.8 GB per process. Disk: 35 MB models + ~1 GB packages (CPU torch).

## Setup
```bash
python -m venv .venv && .venv\Scripts\activate
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu      # or the cu126 index on NVIDIA
pip install -r requirements.txt pytest
python smoke_test.py
python -m pytest -v tests
```
Fully offline: no downloads at run time.

## Use
```python
import sys; sys.path.insert(0, "path/to/package/sign_recognition")
from sign_recognition_adapter import SignRecognizer
rec = SignRecognizer.load("path/to/package/model", device="cpu", arabic_map=ARABIC)   # once at start-up
result = rec.recognize_video(video_bytes)          # or a file path
```
Options: `mirrored_input=True` (client sends a mirrored selfie preview), `try_rotations=True` (portrait clip without rotation
metadata; up to 3× time), `crop_to_person=True` (exploratory, signer far from the camera; ~2× time). Threshold: `SignRecognizer.THRESHOLD = 0.45`
(value from the owner's code; his README says 0.7 — at 0.7 only 8.7 % of clips get a word).

### Output (actual)
```json
{"status": "recognized", "label": "happy", "label_id": 105, "confidence": 0.6687,
 "top3": [["happy", 0.6687], ["please", 0.0067], ["beside", 0.0052]], "arabic": "سعيد",
 "frames": 64, "hand_frames": 64, "model": "moali-asl250",
 "preprocessing": {"mirrored_input": false, "cropped": false, "rotation": 0}}
{"status": "unknown", "reason": "low_confidence" | "no_hands" | "too_few_hand_frames", "top3": [...], ...}
{"status": "error", "code": "invalid_input" | "decode_failed" | "too_large" | "too_long" | "inference_failed"}
```
Input contract: ONE isolated sign, ≤ 10 s, ≤ 25 MB, any OpenCV-readable video (MP4/WebM/MOV…), upright, unmirrored (or set the flags).

### Mapping into Noor's `POST /api/sign/recognize`
The existing schema was not available. Map `recognized` → your "recognized" result (label / label_id / confidence / Arabic),
`unknown` → your "unknown" result (show "I could not recognise the sign, please try again"), `error` → 4xx with the code.
Run it in a thread (`await asyncio.to_thread(rec.recognize_video, data)`), one model per worker process.

## Original owner README — corrections
The owner's `readme_md.md` mentions `live_inference.py`, `model_best.pt` and `model_history.json` (not shipped) and a threshold of 0.7
(the code uses 0.45). This package documents the shipped files and the code's actual behaviour.
