# Known limitations and risks (v0.3.0)

1. **No real smartphone validation.** All quantitative results use Berkeley BSDS300 photos with
   synthetic Gaussian/box/motion blur and synthetic brightness reduction, plus 10 public-domain
   pilot photos (one genuine motion-blur photo). Real-world accuracy is unknown. Follow
   `docs/REAL_WORLD_VALIDATION_PROTOCOL.md` before any user trial.
2. **Small evaluation sets.** 294 test images (98 source scenes) and 69 validation images. A 100%
   selective accuracy on 279 classified test images still has a 95% lower bound of ≈ 98.6%
   (and says nothing about real phones).
3. **Confidence is not calibrated.** Temperature scaling on the synthetic validation set was
   degenerate (perfect separation); the `confidence` field is a ranking score only.
4. **Thresholds come from synthetic data.** `dark_threshold` 47.9, `blur_threshold` 200.3 and the
   veto 72 were derived from BSDS train/val. Phone sensors, night modes, HDR and denoising will shift
   brightness and Laplacian statistics; expect more `uncertain` answers on real phones until
   re-fitted on real calibration photos.
5. **Mild blur and downscaled frames** often give `uncertain` (by design). Images that were heavily
   downscaled by the app before upload look "blurry" to the Laplacian rule — send frames at ≥ 640 px.
6. **Dim but readable** scenes (brightness 40–70) are frequently `uncertain` or `too_dark`.
7. **Not covered:** overexposure/glare, finger over lens, framing/centering, distance, object presence.
   The guide cannot assure detection accuracy or user safety.
8. **Licensing.** BSDS300 is licensed for non-commercial research/education; the trained weights
   derive from it and from ImageNet-pretrained MobileNetV3. Check distribution rights before any
   public or commercial release.
9. Torch is a heavy dependency (~200 MB CPU wheel / ~2.5 GB CUDA wheel) for a 6 MB model; if Noor
   already ships torch (for the detector) the marginal cost is small.
