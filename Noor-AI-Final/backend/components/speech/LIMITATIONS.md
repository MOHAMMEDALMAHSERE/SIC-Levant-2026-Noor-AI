# Known limitations (v1.0)
- **No real-speech evaluation.** All transcription checks use 4 synthetic XTTS samples (Levantine voice, clean audio). Real users, noise,
  accents, children, phone microphones: untested. Do not quote WER from these samples as real-world accuracy.
- Intent accuracy is the owner's synthetic/template-based validation; real transcripts may differ.
- Speed (test laptop, 13 Dec, 3.5 s clip): GPU large-v3-turbo int8_float16 ≈ 2.1 s; CPU small int8 ≈ 2.2–2.4 s (lower accuracy: WER 0.28–0.44 vs 0.17 on the 4 synthetic samples).
- `intent_svm.joblib` is a pickle: load only files you trust (it is produced by `train_intent.py`).
- First run downloads ~1.1–2.7 GB of models unless pre-cached.
