"""Run the real v0.3.0 guide over the regenerated BSDS300 evaluation manifest (any split).
Usage: python tools/replay_bsds_v030.py <GCG-training root with data/splits/bsds/manifest.csv> [split] [out.csv]"""
import csv, json, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gentle_camera_guide import GentleCameraGuide

root, split = Path(sys.argv[1]), (sys.argv[2] if len(sys.argv) > 2 else "test")
out = Path(sys.argv[3] if len(sys.argv) > 3 else f"v030_bsds_{split}.csv")
g = GentleCameraGuide.load(Path(__file__).resolve().parents[1] / "model", device="cpu", threads=2)
rows = [r for r in csv.DictReader(open(root / "data/splits/bsds/manifest.csv")) if r["split"] == split]
trace = []
for r in rows:
    res = g.analyze((root / r["path"]).read_bytes())
    trace.append(dict(path=r["path"], kind=r["kind"], label=r["label"], status=res["status"],
                      prediction=res.get("label") or "", suggested=res.get("suggested_label") or "",
                      confidence=res.get("confidence"), rule=res["signals"]["rule_label"],
                      vetoed=res["signals"]["too_dark_vetoed"]))
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(trace[0])); w.writeheader(); w.writerows(trace)
cls = [t for t in trace if t["status"] == "classified"]
summary = dict(split=split, n=len(trace), classified=len(cls), coverage=len(cls) / len(trace),
               selective_accuracy=sum(t["prediction"] == t["label"] for t in cls) / max(1, len(cls)),
               uncertain_by_true_label=dict(Counter(t["label"] for t in trace if t["status"] == "uncertain")),
               uncertain_suggestion_correct=sum(t["suggested"] == t["label"] for t in trace if t["status"] == "uncertain"),
               vetoed=sum(t["vetoed"] for t in trace))
print(json.dumps(summary, indent=2))
