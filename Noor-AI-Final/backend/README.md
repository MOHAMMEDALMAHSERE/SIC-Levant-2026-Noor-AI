# Noor AI backend · Phase 1

FastAPI serves the eight core routes in the [draft API contract](../docs/api-contracts-v0.1.md). Each model operation has a deterministic mock. This milestone lets the team exercise the media, UI, validation and workflow boundaries before weights or recorded sign assets arrive.

## Run locally on Windows

In PowerShell, open `backend/` inside your checkout. See the root [Windows setup guide](../docs/SETUP.md) for tested versions and FFmpeg configuration. With the existing environment, run the last command below. On a fresh checkout, first create the environment and install the requirements. Calling the environment's Python directly also works when PowerShell restricts activation scripts.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt -c constraints-windows.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Keep that terminal open. In a second terminal run the [frontend](../frontend/README.md). Swagger UI is at `http://127.0.0.1:8000/docs`. The frontend uses `http://127.0.0.1:5173`. Development CORS allows localhost and 127.0.0.1 on ports 5173 and 4173.

Sign uploads also need an FFmpeg executable with H.264 decoding. To select one, set `$env:NOOR_FFMPEG` to its full path before starting Uvicorn or pytest. Otherwise the backend checks PATH and then an optional machine-local path in `.work/ffmpeg-path.txt`. A missing decoder produces a service error for a valid MP4. It does not affect the other routes.

## Routes and runnable fixtures

| Route | Input | Phase 1 behavior |
| --- | --- | --- |
| POST /api/sign/recognize | Multipart video, sign_language_id=asl | A decoded short MP4 yields the fixture label tv with Arabic display text تلفزيون. Unknown has no prediction. |
| POST /api/sign/lookup | JSON text, sign_language_id and optional language | تلفزيون selects the labeled demo card video. مقطع exercises a missing asset. Other words are unsupported. Positions preserve the source order. |
| POST /api/speech/transcribe | Multipart audio and optional language | Non-silent demo WAV returns شو قدامي؟. Digital silence yields no_speech. |
| POST /api/intent/predict | JSON text and optional language | شو قدامي؟ exercises describe_scene. مساعدة requests clarification. Other unsupported inputs have an explicit outcome. |
| POST /api/vision/analyze | Multipart image | The default fixture returns one simulated chair at normalized xyxy coordinates, using the uploaded image dimensions. |
| POST /api/speech/synthesize | JSON text with optional language and output_format | Returns a playable 0.2-second WAV tone with request ID, draft version and execution headers. Errors use the shared JSON shape. |
| POST /api/assistant/ask | Multipart text **or** audio, optional image | Audio passes through STT. Usable text passes to intent, then a visual command with an image passes to vision. A template names only returned detections. |
| GET /api/health | No body | HTTP 200 reports backend liveness, each configured adapter and models_ready. Six mock adapters yield models_ready=false. |

Use the assistant in React to submit **شو قدامي؟**. Submit again with a PNG to get the visibly simulated description. Use the separate audio button to request a playable tone. The demo video contains a text card. It demonstrates lookup and playback only. Neither the chair nor the transcript describes the uploaded content in mock mode. ASL labels may have Arabic display text.

For repeatable negative cases on the default mock server, set the request header `X-Noor-Mock-Scenario` to one of `sign-unknown`, `sign-failure`, `stt-no-speech`, `stt-unclear`, `stt-failure`, `vision-empty`, `vision-unavailable` or `tts-failure`. For example, sending `vision-unavailable` with a visual assistant command and an image preserves the recognized intent, returns HTTP 200 with a partial result and records the failed stage. The standalone vision route returns 503 for the same outage. A failure before useful work returns a JSON error. The scenario header is rejected for an injected registry or configured model mode.

## Implementation and handoff

| Location | Responsibility |
| --- | --- |
| app/main.py, schemas.py | Public endpoints, Pydantic types and response envelopes |
| app/transport.py, media.py, errors.py | Body limits, field and media validation, bounded inference and public errors |
| app/config.py | Environment settings and loopback development origins |
| app/adapters.py, mocks.py | Callable registry, validation of owner outputs, stable label mappings and deterministic fixtures |
| app/services.py | Assistant stage coordination, partial results and Arabic descriptions |
| assets/demo.mp4, tests/test_api.py | Simulated sign asset and contract/adapter tests |

Uploads use provisional transport profiles. Audio accepts PCM16 WAV, mono/stereo, 8–48 kHz, up to 10 seconds. Images accept single-frame JPEG/PNG, up to 4096 pixels per side and 12 megapixels, with orientation applied. Video accepts short H.264 MP4, up to 5 seconds, 600 frames and 2,073,600 pixels per frame, with a 1920-pixel side limit. The default byte ceilings are 10 MiB audio, 5 MiB image and 20 MiB video. Override them with positive integers in `NOOR_AUDIO_BYTES`, `NOOR_IMAGE_BYTES` or `NOOR_VIDEO_BYTES`. These settings govern the demo HTTP interface. Each owner still defines input normalization and model preprocessing.

Media is submitted on user action. Uploads have no persistent media store. A sign callable gets a generated, request-scoped local path, removed after its worker finishes even on failure. Other adapters receive in-memory data. Single-process inference capacity is one. A competing request can receive 429. Worker budgets are 15 seconds for standalone inference, 20 seconds for synthesis and 45 seconds for the assistant. Timing out the response does not kill an owner's Python thread. Capacity stays reserved until the worker finishes.

`NOOR_MODE=mock` is the default. In `model` mode each unconfigured module is unavailable and its inference call returns 503. To integrate a handoff, construct an `Entry(function, "model")` for the module in a `Registry` and supply that registry to `create_app`. Register any desired mock modules explicitly. The envelope records which execution modes a workflow invoked. Malformed owner output produces an integration error. No model-specific score is generated by the backend.

| Owner | Before enabling a real module |
| --- | --- |
| Mohammed Ali · sign | Provide the tested recognize_sign(video_path) callable, weights, versioned isolated-ASL labels, supported media, recognized/unknown examples and score meaning. The owner retains the 48-frame, 88-landmark preprocessing. |
| Zahraa Altekreeti · vision | Provide one tested analyze_frame(image) result combining both detectors, stable class mappings, image dimensions, optional score semantics and normalized xyxy boxes. The adapter rejects pixel boxes and retains overlapping classes. Confirm the decoded image representation and coordinate orientation. |
| Mohammad Saleh · STT | Confirm callable, supported containers/codecs, duration, Arabic varieties, processing requirements and how to distinguish silence from unclear speech. |
| Eman Sawalha · intent and lookup | Supply the intent registry and parameter schemas, clarification examples, sign vocabulary, sequence ordering and reviewed, licensed recorded assets. Approve each new executable intent before expanding assistant dispatch. |
| Khuzama Alabdulhamid · TTS | Supply Arabic text-to-audio callable, output format, sample rate, normalization and failure cases, plus a tested playable sample. FastAPI and Pydantic are owned by integration. |

For each handoff record dependency and weight versions, licensing, CPU/GPU needs, measured latency, evaluation and known limitations. Re-run contract tests using owner-provided examples, then verify the same workflow through React. The real models, dialect coverage, navigation safety, capture devices and continuous streaming have no validation in this milestone.

Override the positive timeout budgets before startup with `NOOR_INFERENCE_SECONDS`, `NOOR_SYNTHESIS_SECONDS` and `NOOR_ASSISTANT_SECONDS`. The assistant uses one overall workflow deadline.

## Repeat the checks

```powershell
# From backend/
New-Item -ItemType Directory -Path .work -Force | Out-Null
$pytestTemp = '.work/pytest-' + [guid]::NewGuid().ToString('N')
.\.venv\Scripts\python.exe -m pytest -q --basetemp=$pytestTemp
# From frontend/ with its installed dependencies
npm.cmd run typecheck
npm.cmd run lint
npm.cmd run build
npm.cmd run test:e2e
```

Use a dedicated pytest temporary directory. The sign decode tests require FFmpeg. The Playwright suite starts a loopback preview and a mock backend, or reuses an existing backend on port 8000. Run it with mock mode and working FFmpeg. Tests use installed Microsoft Edge by default. The integration suite submits React forms to FastAPI and checks returned JSON, decoded WAV metadata and playable MP4.
