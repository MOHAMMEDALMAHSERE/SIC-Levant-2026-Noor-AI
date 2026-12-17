# Known limitations (v1.0)
- **Not safety-validated.** Obstacle / path / hazard outputs are assistive hints, not a mobility aid. No field test with blind users.
- **Distances are not calibrated.** Depth Anything V2 "metric" output was never compared with measured distances for this camera.
  Metres are not spoken by default; near/far buckets come from the same uncalibrated estimate. No measured-distance images were available.
- Detector quality: owner-reported validation mAP50 0.588 (v7). Independent tests used 2 public photos + 1 synthetic sign; no field data.
- OCR: EasyOCR ar+en; one synthetic sign tested; real signage, curved text and handwriting untested.
- Zero-shot objects need the YOLOE text encoder `mobileclip2_b.ts` (~254 MB) — not included (Apple licence); place it in `models/`.
- Depth (+~100 MB model, ~1 s/frame CPU) and BLIP captions (~1 GB) are optional and off by default.
- Speed (test laptop, 13 Dec, bus.jpg): CPU i5-10500H detect 75 ms, describe 74 ms (load 18 s); GPU GTX 1650 detect 37 ms, describe 40 ms (load 14 s). Depth+BLIP on CPU is slow (seconds per frame).
- Depth: only the outdoor metric model was tested offline (indoor `metric_indoor`, the module default, is downloaded on first use).
