# Noor AI — Arabic emotional TTS (XTTS-v2 fine-tuned), integration package v1.0

**Owner:** Khuzama Alabdulhamid (fine-tuned model, `tts_inference.py`, reference clips). **v1.0 setup fixes + service wrapper:** independent testing, 10–13 Dec 2026.
**Status:** ready for integration. Verified on a 4 GB GTX 1650 (GPU) and on CPU (i5-10500H): CPU works but is ~2x slower per sentence (see LIMITATIONS.md). Licence: non-commercial (CPML).

## Required large asset (not in the ZIP — avoid duplicating 1.9 GB)
`model/model.pth` from the owner's `handoff_package/model/model.pth` (in `drive-download-20261208T081632Z-1-001`):
- SHA-256 **35ab19db6bc361e8a65980e95bab94e58fbc12520b75699167b2bacd60a6ee4e** (matches the owner's `checksums.txt`; the owner's README shows a
  different hash `ffc74167…` — that README value is wrong).
- Copy it into `model/` or set `NOOR_TTS_MODEL_DIR` to the folder holding `model.pth` (with `config.json`, `vocab.json`, both included here).

## Contents
`tts_service.py` (entry point `TextToSpeech`), `tts_inference.py` (owner, unchanged), `model/config.json`, `model/vocab.json`,
`refs/` (4 emotion reference clips + source), `samples/` (owner's sample outputs), `noor_tts_bridge.py` (live-assistant speaker, owner of the app),
`tests/`, `smoke_test.py`, `ORIGINAL_README_ar.md`.

## Setup (separate environment — conflicts with the vision/STT environment's transformers version)
See `requirements.txt` (exact working versions). Then:
```bash
python smoke_test.py cuda        # writes smoke_out.wav
python -m pytest -v -rs tests
```

## Use
```python
from tts_service import TextToSpeech
tts = TextToSpeech(device="cuda")                       # once; ~1.9 GB model, GPU memory ≈ see report
r = tts.synthesize("قدامك باب على يمينك.", emotion="calm")     # emotion: calm | warning | cheerful | sad | auto
# r = {"status":"ok","wav_bytes":b"RIFF...","sample_rate":24000,"channels":1,"format":"wav_pcm16","duration_s":...,
#      "emotion":"calm","alert_tone":false,"synthesis_s":...,"real_time_factor":...}
for chunk in tts.stream(text, "warning"): ...           # float32 24 kHz chunks (lower time-to-first-audio)
```
Errors: `{"status":"error","code":"empty_input|too_long|unknown_emotion|inference_failed"}` (max 1000 characters per call; split longer text).
`warning` (or warning words in the text) prepends an alert tone unless `alert=False`.

### Mapping: `POST /api/speech/synthesize` → `TextToSpeech.synthesize` → return `wav_bytes` as `audio/wav` (or stream chunks).
Run TTS as a **separate worker process/service** (own environment, GPU); call it from the main backend over HTTP/queue.
