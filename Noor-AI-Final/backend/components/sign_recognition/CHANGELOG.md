# Changelog — Mohammed Ali sign recognition

Original component: `SIC-Levant-2026-Noor-AI-MoAli.zip` (SHA-256 8cdd2be3…75dfc) by Mohammed Ali:
`Noor-AI/best_model/model.pt`, `holistic_landmarker.task`, `live_inference.ipynb`, `train_kaggle.ipynb`.
**The trained checkpoint, the MediaPipe task and the model/preprocessing code are unchanged** (`model/`, `sign_recognition/moali_model_verbatim.py`
is a verbatim copy of the notebook definitions).

## v1.0-integration (13 Dec 2026) — independent work, NOT by the owner
| ID | Change | Where | Verified |
|---|---|---|---|
| M1 | Standalone entry point: `SignRecognizer.load()` once, `recognize_video(bytes|path)`, `recognize_landmarks(T×543×3)` | `sign_recognition/sign_recognition_adapter.py` | 9/9 tests 13 Dec (laptop + Linux); v1.0: 19/19 on the test laptop (CPU + GPU), clean extract |
| M3 | Explicit result states `recognized` / `unknown` (no_hands, too_few_hand_frames, low_confidence) / `error` | adapter | tests |
| M4 | Hand-presence gate (≥ 8 hand frames, as in the notebook) inside inference | adapter | tests (black video → unknown/no_hands) |
| M9 | Safe checkpoint loading `torch.load(weights_only=True)` (pickle inspected: tensors + dict only) | adapter | tests |
| – | Input limits: ≤ 25 MB, ≤ 10 s; empty / non-video / truncated → error codes; never raises | adapter | tests |
| M8 | Rotation metadata applied (`CAP_PROP_ORIENTATION_AUTO`); opt-in `try_rotations=True` retries 90°/270° for portrait clips without metadata | adapter | test: rotated clip recovered only with the option |
| – | `mirrored_input=True` flips selfie-preview videos back (model expects the unmirrored camera view, as the notebook) | adapter | test |
| M2 | Experimental `crop_to_person=True` for distant signers (second MediaPipe pass on the person box, fixed 25 % margin, chosen a priori) | adapter | exploratory, default off: on 70 of the 195 clips top-1 unchanged (43/70) and accepted words fell 24 → 20 (correct 23 → 19) — no benefit shown |
| M5 | Corrected documentation (threshold 0.45 = code value; which files exist) | README.md | – |
| M6 | Pinned, verified dependencies | requirements.txt | laptop + Linux |
| M7 | Optional Arabic labels via `arabic_map` (from the shared vocabulary file; 177 identical-gloss labels, Arabic meanings not reviewed by a signer) | adapter + shared vocabulary package | test |

Not changed: model weights, architecture, threshold value (0.45 from the owner's code; not tuned on any evaluation data).
