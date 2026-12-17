# Changelog — Khuzama Alabdulhamid Arabic TTS
Original: `handoff_package/` (model.pth, config.json, vocab.json, refs/, samples/, tts_inference.py, requirements.txt, checksums.txt, README.md).
Model, config, vocab, references and `tts_inference.py` are **unchanged**.

## v1.0-integration (13 Dec 2026) — independent fixes, NOT by the owner
| Problem (10 Dec report) | Fix |
|---|---|
| `pip install coqui-tts` ignored the pinned versions → newer transformers broke XTTS | `requirements.txt`: install order + exact pins that worked (transformers 5.22.1, tokenizers 0.23.3, huggingface-hub 1.33.0, numpy 2.4.6) |
| Missing `six` dependency of coqui-tts 0.28 | added |
| torchcodec needs FFmpeg shared DLLs (Windows) | documented; `tts_service.py` adds the winget FFmpeg folder or `NOOR_FFMPEG_BIN` |
| README checksum wrong (`ffc74167…`) | correct value documented: `35ab19db…` (= owner's checksums.txt, verified) |
| No reusable callable for the backend; app connection only via a patch | new `tts_service.py` (load once, validation, WAV bytes, structured errors, streaming) |
| Multi-sentence answers failed in one XTTS call (laptop test 13 Dec, 250-char text) | `tts_service.split_text`: pieces ≤150 chars (XTTS Arabic limit ~166), joined with 0.15 s pauses; alert tone only once |
| Live app connection | `noor_tts_bridge.py` + `noor_app.py --xtts` (in the orchestration package) |
