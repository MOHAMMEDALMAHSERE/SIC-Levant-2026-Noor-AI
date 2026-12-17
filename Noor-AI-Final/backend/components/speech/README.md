# Noor AI — Arabic speech-to-text + intent, integration package v1.0

**Owner:** Mohammad Saleh (`stt_model.py`: Faster-Whisper pipeline, e5-base + SVM intent classifier, emergency fast path,
entity extraction, cue rules). **v1.0 fixes + service wrappers:** independent testing, 10–13 Dec 2026.
**Status:** ready for integration. Accuracy on **real human Arabic speech is not measured** (only synthetic XTTS samples) — see `LIMITATIONS.md`.

## Contents
| Path | What |
|---|---|
| `stt_service.py` | **entry points** `SpeechToText` (audio → text) and `IntentService` (text → intent), separately loadable |
| `stt_model.py` | owner's pipeline with the v1.0 fixes (`patches/stt_model.py.diff`) |
| `train_intent.py` | trains + saves the intent model once (`models/intent_svm.joblib`) |
| `models/intent_svm.joblib` | saved intent classifier (5.9 MB, SHA-256 7555aa3a…45782; trained 10 Dec with the owner's code/templates on the test laptop; loads without retraining) |
| `tests/`, `smoke_test.py`, `tools/compare_whisper_configs.py` | real-model tests; config comparison |

## Model downloads (first run, then offline)
- Whisper: GPU → `large-v3-turbo` (~1.6 GB), CPU → `small` (~0.5 GB), from Hugging Face via faster-whisper. Set `HF_HUB_OFFLINE=1` afterwards.
- Intent embedder `intfloat/multilingual-e5-base` (~1.1 GB).
- GPU needs CUDA 12 cuBLAS + cuDNN 9 (`pip install nvidia-cublas-cu12 nvidia-cudnn-cu12`); v1.0 checks them **before** choosing the GPU
  plan, so the 1.6 GB turbo model is not downloaded on machines that would fall back to CPU anyway.

## Setup
```bash
python -m venv .venv && .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu     # or cu126
pip install -r requirements.txt pytest
python smoke_test.py                  # first run downloads the models
python -m pytest -v -rs tests
```

## Use
```python
from stt_service import SpeechToText, IntentService
stt = SpeechToText(device="auto")             # once
nlu = IntentService("models")                 # once; raises if the saved model is unusable (no silent 20-min retraining)
r = stt.transcribe(audio_bytes)               # {"status":"transcribed","text":...,"confidence":...,"duration_s":...}
i = nlu.predict(r["text"])                    # {"status":"ok","intent":"describe_scene","entities":{...},"is_emergency":false,...}
```
Audio: any format PyAV decodes (WAV, MP3, OGG/Opus, WebM, M4A), mono-mixed to 16 kHz; 0.3–30 s; ≤ 25 MB.
`status`: `transcribed` | `no_speech` (`silence` / `too_short` / `no_text` / `degenerate`) | `error` (`empty_input`, `decode_failed`,
`too_large`, `too_long`, `invalid_input`, `inference_failed`). `confidence` = exp(mean avg log-prob) — a decoder score, not accuracy.
Intent output = owner's `IntentResult` (`intent`, `confidence`, `entities`, `is_emergency`, `needs_confirmation`, `raw_intent`, `alternatives`, …).

### Mapping
- `POST /api/speech/transcribe` → `SpeechToText.transcribe`
- `POST /api/intent/predict` → `IntentService.predict` (owner: Mohammad Saleh; separable from STT)
Run in a thread pool; one instance per worker; Whisper turbo + e5 on the same 4 GB GPU as other models was tested on 10 Dec (all models together fit).
