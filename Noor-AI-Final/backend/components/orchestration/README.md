# Noor AI — shared assistant orchestration v1.0

Shared logic used by more than one model package, kept here so it is not duplicated:

| File | Origin | Purpose |
|---|---|---|
| `assistant_pipeline.py` | **new** (independent integration work) | `Assistant.ask(audio|text, image)`: STT → intent → vision (only if needed) → Arabic reply → optional TTS; per-stage status, no invented answers |
| `hybrid_responder.py` | owner's team file (rules + optional Ollama LLM) | Arabic reply wording. **v1.0 change:** exact metres are not spoken unless `NOOR_SPEAK_METRES=1` (depth not calibrated) |
| `noor_app.py` | Zahraa (live webcam/mic app) | **v1.0 fix:** first question on the first frame answers from that frame; `--xtts` option (XTTS bridge) |
| `noor_tts_bridge.py`, `noor_app_xtts.patch` | owner's team (XTTS speaker for the live app) | unchanged |

Failure behaviour: `no_input`, `no_speech`, `needs_image` (with a short Arabic prompt), `unsupported` (`stt_unavailable`,
`intent_unavailable`, `vision_unavailable`), `error` (`vision_decode_failed`, …). Ollama/BLIP/depth are optional and off by default.

Environment: runs in the **vision + STT environment**; TTS should be called as a separate service (different transformers version).
Tests: `python -m pytest -v -rs tests` with the vision and STT packages extracted next to this folder.
