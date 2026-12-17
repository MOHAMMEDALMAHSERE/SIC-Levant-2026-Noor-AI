# Evidence index
| File | What |
|---|---|
| laptop_verification_phase1.json | Laptop: environment, BSDS regeneration, manifest comparison, baseline + checkpoint replay (CPU/GPU), pilot predictions, v0.2.0 timing |
| laptop_v030_phase2.json, laptop_logs/ | Laptop: v0.3.0 pytest (39 passed), smoke, timing, cold start, original v0.2.0 unittest output (36/37), hardware, pip freeze, ZIP checks |
| bsds_analysis_probes.json | Workspace: test metrics, confusion matrices, test errors, 21 graded robustness probes, val-selected settings (T=1.0) |
| bsds_analysis_temperature_fit_variant.json | Same analysis with fitted T=0.63 (not adopted) |
| v030_bsds_{val,test}.csv + summaries | Per-image v0.3.0 outputs on regenerated BSDS300 |
| pilot_v020_vs_v030.json | 46 pilot images: v0.2.0 CNN, rule and v0.3.0 per image |
| probes.png, errors.jpg | Figures used in the report |
Synthetic-defect evidence only; no real smartphone data exists yet.
