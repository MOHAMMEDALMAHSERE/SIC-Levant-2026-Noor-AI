# Known limitations (v1.0) — experimental integration only

- **Isolated sign recognition, 250 ASL signs** (Google ISLR / Kaggle vocabulary). One sign per clip. Not continuous signing, not Arabic Sign Language.
- **Independent accuracy is modest** (195 dictionary clips with new signers/cameras, 13 Dec): top-1 49.7 %, top-5 62.6 %;
  73 % on close-up 640×480 clips, 17 % on far-signer 1024×576 clips. At threshold 0.45 only 25.6 % of clips get a word (96 % of those correct).
  The owner's 76.15 % is on his Kaggle validation split and was not re-measured. Real Noor users have not been tested.
- **Unknown signs:** no "unknown" class; out-of-vocabulary signs can be accepted (3 of 8 at 0.45, e.g. fingerspelled D-O-G → *dog* 0.76).
- **Confidence** is softmax of a label-smoothed model, not a calibrated probability.
- **Speed:** MediaPipe Holistic ≈ 50 ms/frame on the test laptop CPU (≈ 3 s per 2-s clip); real-time webcam use is not feasible on CPU.
- **Rotation/mirroring:** portrait videos need metadata or `try_rotations=True`; mirrored previews need `mirrored_input=True`.
- `crop_to_person` is exploratory and showed no benefit (70 of 195 clips, run stopped early: top-1 43/70 both ways; accepted words 24 → 20). Keep it off. `try_rotations` triples worst-case time.
- No evaluation script, training history or confusion matrix were shipped by the owner (M11). GitHub branch not compared (GitHub refused automated access).
- Recommendation: **feature-flag, label as experimental**, offer a "show me the sign list / try again" fallback.
