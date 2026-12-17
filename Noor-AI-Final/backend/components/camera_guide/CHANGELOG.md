# Changelog

## v0.3.0 — 12 Dec 2026 (integration handoff)
Model weights are **unchanged**: `model/best.pt` is byte-identical to the v0.2.0
`models/bsds/selected/best.pt` (= `partial`, SHA-256 3c05facb…ef7). No retraining.

### Added
- `gentle_camera_guide` package: load-once inference from **bytes or Pillow images**, CPU or CUDA,
  no training libraries (no scikit-learn/scipy), no network access, no file paths from callers.
- Input validation before full decode: empty, >10 MB, unsupported format (GIF, animated), corrupt,
  truncated, < 32 px, > 32 MP (header check), aspect ratio > 8.
- Explicit `uncertain` state and bilingual (Arabic/English) advisory text.
- Hybrid decision (`model/decision.json`): CNN + v0.2.0 brightness/Laplacian rule must agree and
  CNN confidence ≥ 0.80, otherwise `uncertain`.
- `too_dark` brightness veto (mean luminance ≥ 72 ⇒ not too_dark).
- Checkpoint SHA-256 verification at load (`model/SHA256SUMS.txt`), metadata + forward self-check.
- FastAPI adapter (`POST /api/vision/quality`, `GET /api/vision/quality/health`), Pydantic models,
  `advisory_for_bytes()` hook for the existing `/api/vision/analyze`, bounded concurrency.
- 39 automated tests (real checkpoint), smoke test, examples, BSDS replay tool, real-photo evaluation
  tool, real-world validation protocol, integration guide.

### Fixed (v0.2.0 behaviour)
- **False `too_dark` on bright images** (genuine camera-motion photo: too_dark 0.87; sharp brick /
  text textures: too_dark ≥ 0.99; 4/98 clean BSDS test originals). Fixed by the brightness veto.
- Silent high-confidence errors: disagreements now return `uncertain` instead of a label.
- v0.2.0 `Guide.predict` accepted filesystem paths and returned exception text to callers; v0.3.0
  accepts bytes/images only and returns safe error codes.
- v0.2.0 allowed aspect ratios up to 32 and had no byte-size limit.

## v0.2.0 — Dec 2026 (model owner)
BSDS300 experiment, head-only and partial fine-tuning, combined threshold baseline, 37 tests.

## v0.1.0 — Dec 2026 (model owner)
Pilot implementation on 10 CC0/public-domain images.
