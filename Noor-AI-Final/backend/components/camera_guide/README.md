# Gentle Camera Guide v0.3.0 — Noor AI integration handoff

Advisory image-quality check for Noor AI: tells a blind or low-vision user, gently, when a camera
frame is probably **blurry** or **too dark**, or says nothing when it is **usable**. When unsure it
returns **uncertain** instead of guessing. It never blocks Noor's detector or any other feature.

## Quick start (Windows or Linux, Python 3.11–3.13)
```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt   # CPU torch is enough; CUDA optional
python smoke_test.py                  # ~5 s, exit code 0 = OK
python -m pytest -v tests             # 39 tests, real checkpoint (GPU test skips without CUDA)
python examples/standalone_example.py tests/data/coffee.png
```

## Use from Python
```python
from gentle_camera_guide import GentleCameraGuide
guide = GentleCameraGuide.load("model", device="auto", threads=2)   # once per process
result = guide.analyze(jpeg_bytes)                                  # or a Pillow image
# {"status": "classified"|"uncertain"|"error", "label": ..., "advice": {"en","ar"}, ...}
```

## Use from FastAPI (Noor backend)
See `docs/INTEGRATION_GUIDE.md` and `examples/noor_backend_example.py`:
`app.include_router(build_router())` + `init_guide("model")` in the lifespan hook.

## What is inside
| Path | Content |
|---|---|
| `gentle_camera_guide/core.py` | inference, validation, hybrid decision |
| `gentle_camera_guide/fastapi_adapter.py` | router, Pydantic models, advisory hook |
| `model/` | unchanged v0.2.0 checkpoint + labels, preprocessing, decision settings, checksums |
| `tests/` | 39 pytest tests incl. 4 regression tests; CC0/public-domain test images |
| `tools/` | `replay_bsds_v030.py` (BSDS evaluation), `evaluate_folder.py` (real photos) |
| `evidence/` | verification results, BSDS and pilot predictions, analysis, test logs |
| `docs/` | integration guide, real-world validation protocol |
| `CHANGELOG.md`, `LIMITATIONS.md` | what changed and what is still unknown |

## Method in one paragraph
MobileNetV3-Small (ImageNet-pretrained, last three blocks + head fine-tuned by the model owner in
v0.2.0) produces three logits. In parallel, the v0.2.0 rule computes mean luminance and Laplacian
variance on the same 224×224 view. A frame with luminance ≥ 72 cannot be `too_dark` (fixes the
v0.2.0 false-darkness bug). The answer is `classified` only if the CNN is ≥ 0.80 confident **and**
the rule agrees; otherwise `uncertain` with a suggested label. On the regenerated BSDS300 test set
this classifies 279/294 images (94.9%) with 279/279 correct; the 15 uncertain cases are mostly
borderline darkness. These are synthetic-defect results: **real smartphone validation is pending.**

Model checksum (SHA-256): `3c05facbf4516f5392b78f010d29d0e3e8ac8b0d11ffbb83ce83eb6e8309bef7`
