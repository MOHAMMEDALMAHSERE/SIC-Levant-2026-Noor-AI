# Noor AI – Final changelog (v0.2, 15 December 2026)

Baseline: Nour Al Houda Tabaja's website `Noor-AI-SIC` (React + TypeScript + Vite + Tailwind; FastAPI +
Pydantic; mock adapters, contract 0.1-draft). The original archive was not modified; this release is a
copy with the changes below. Model packages are the verified 13 Dec handoffs, copied unchanged.

## Integration (real models)
- New `NOOR_MODE=model`: `backend/app/integrations/` connects the API to the team's models through a
  runtime that loads them in the background and reports `idle / loading / ready / error / disabled`.
- In-process: Zahraa's vision (detections, direction, Arabic description, OCR), Nour's Gentle Camera
  Guide v0.3.0, Mohammad Saleh's STT + intent, Eman's sign retrieval, the orchestration responder.
- New isolated workers (`backend/workers/`): Mohammed Ali's sign recogniser and Khuzama's Arabic XTTS,
  each in its own Python environment, token-protected, one request at a time, no content logging.
- Assistant pipeline: STT → intent → (camera guide ∥ vision) → grounded Arabic reply. The camera guide
  never blocks analysis; poor quality adds an Arabic hint and a `CAMERA_QUALITY` warning.
- Text-to-sign serves Eman's validated clips from `/media/signs/<file>` with Range support and
  path-traversal protection; returns ordered units and missing words.
- No metre distances are reported (uncalibrated depth); vision outputs normalised boxes and
  direction/near-far words only.

## API (contract 0.1-draft → 0.2, backwards-compatible additions)
- `GET /api/ready` (503 until every enabled model is ready); `/api/health` per-model status + detail.
- New optional fields: `prediction.gloss`, `detection.direction/proximity`, `vision.description`,
  `camera_quality {status,label,advice}`, `assistant.response_source`, component status `loading`.
- `speech/synthesize` accepts `style` (auto, calm, warning, cheerful, sad); long answers allowed
  (generated WAV up to 600 s is validated separately from the 10 s upload limit).

## Website
- Sign to text: one 3-second recording with a 1-second "get ready", large result, ASL gloss, clear
  retry messages (no hands / low confidence); upload fallback kept.
- Text to sign: clips listed in sentence order, "play sentence in order" sequence player, missing words.
- Assistant: automatic Arabic voice (can be switched off, remembered per browser), stop and replay,
  client-side cache of generated speech, labelled browser-voice fallback if XTTS fails, camera-quality
  hint shown at most once per 15 s for the same message.
- Model-aware wording: the "mock" label appears only when the server really runs in mock mode;
  feature boundary texts rewritten to the real limits (isolated ASL, approximate directions).
- Live-capture timeout raised to 80 s for first-call model warm-up.

## Production and deployment
- `python -m app.server`: single-origin production server (website + API), env-configured host/port,
  Host allow-list, extra HTTPS origins, POST rate limit, CSP/security headers, docs disabled.
- `deploy/Dockerfile.backend`, `Dockerfile.sign-worker`, `Dockerfile.tts-worker`, `docker-compose.yml`,
  `.dockerignore`, `.env.example` (compose validated; images not built).
- Requirements per environment: `backend/requirements-models.txt`, `workers/requirements-sign.txt`,
  `workers/requirements-tts.txt`.
- Windows scripts: `SETUP_NOOR`, `START_NOOR`, `STOP_NOOR`, `RUN_REAL_TESTS` (.ps1 + .bat), no admin
  rights, no global installs, nothing downloaded; model files checked by SHA-256.

## Fixes found during laptop verification
- Sign videos were rejected by the original FFmpeg check on FFmpeg 9.x (removed `-vsync` option);
  now uses `-fps_mode passthrough`, and FFmpeg's own reason is logged if a video is rejected.
- Worker errors are now logged with a stack trace (request content never logged).
- Real-model test file runnable without pytest; Windows script no longer stops on Python warnings.

## Tests
- Backend: 94 automated tests pass (77 original updated + 13 model-mode + 4 production server);
  10 real-model checks pass on the laptop (`tests/test_real_models.py`).
- Frontend: typecheck, lint, build pass; Playwright 72/72 runs across desktop, mobile and narrow
  viewports (the 57 original runs, adapted to the 3-second sign recording, plus 5 new tests × 3
  viewports for automatic voice, voice fallback, camera-hint rate limit and sequence playback).

## Attribution
Model owners: Zahraa (computer vision), Khuzama (Arabic TTS / OCR), Mohammad Saleh (STT / intent),
Mohammed Ali (sign recognition), Eman (sign retrieval), Nour Al Houda Tabaja (Gentle Camera Guide,
AI systems engineering, full-stack website, integration lead). Cross-component corrections and this
integration were separate engineering work coordinated by Nour with independent technical assistance.
