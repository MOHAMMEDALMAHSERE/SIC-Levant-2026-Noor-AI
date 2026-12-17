# Changelog — Mohammad Saleh speech-to-text + intent

Original: `stt_model.py` in `drive-download-20261208T081632Z-1-001.zip`. Diff: `patches/stt_model.py.diff`.

## v1.0-integration (13 Dec 2026) — independent fixes, NOT by the owner
| Change | Function | Evidence |
|---|---|---|
| Entity masking identical in training (`--train`) and at run time, so the saved model is reused instead of retrained at every start | `main()` training path (`clf.masker = EntityExtractor(norm).mask`) | 10 Dec: start-up retrained (~20 min CPU) after `--train`; v1.0 test `test_intent_loaded_without_retraining` |
| CUDA preflight (`_cuda_libs_ok`): no GPU plan (and no 1.6 GB download) when CTranslate2 has no device or cuBLAS/cuDNN are missing | `WhisperTranscriber._plan` | v1.0 laptop run |
| GPU out-of-memory reported as OOM (was reported as "missing CUDA libraries") | `_is_cuda_oom`, `WhisperTranscriber.load` | code + message test |
| GPU compute type / beam configurable (`NOOR_WHISPER_GPU_COMPUTE`, `NOOR_WHISPER_GPU_BEAM`); default set from the 13 Dec comparison | `_plan`, `_set_beams` | `tools/compare_whisper_configs.py` on the laptop: int8_float16 default (see report) |
| Service wrappers: validation (empty/garbage/silence/too short/too long), structured results, load once, STT and intent separately | new `stt_service.py` | v1.0 tests |
| `train_intent.py` + saved `models/intent_svm.joblib` | new | v1.0 laptop run |
| faster-whisper 1.2.1 `decode_audio` fails with PyAV 19 (`metadata_errors` argument removed) — every uploaded file failed to decode (laptop, 13 Dec) | `SpeechToText._decode` decodes with PyAV directly (mono, 16 kHz) | laptop run 13 Dec (20/20 tests) |
| Loading the pip cuDNN before torch made torch fail (`WinError 127 cudnn_cnn64_9.dll`) when e5 loaded after Whisper | `_cuda_libs_ok` imports torch first | laptop run 13 Dec (20/20 tests) |
| GPU default `float16` 4x slower than `int8_float16` on the GTX 1650 with identical errors | default `int8_float16`, beam 5 | laptop run 13 Dec (20/20 tests) |

Not changed: training data/templates, intents, thresholds, emergency keywords, entity lists.
