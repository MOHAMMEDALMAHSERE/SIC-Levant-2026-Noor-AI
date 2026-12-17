"""Evaluate the guide on a labeled folder of real photos (see docs/REAL_WORLD_VALIDATION_PROTOCOL.md).

labels.csv columns: file,label_final[,split,phone,condition_intended]
Only rows with label_final in usable/blurry/too_dark are scored. Use --split test to score the
frozen test split only.
"""
import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
from gentle_camera_guide import GentleCameraGuide, LABELS, decode  # noqa: E402

def wilson(k, n, z=1.96):
    if n == 0:
        return (math.nan, math.nan)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 4), round(c + h, 4))


def scores(truth, pred):
    cm = np.zeros((3, 3), int)
    for t, p in zip(truth, pred):
        cm[LABELS.index(t), LABELS.index(p)] += 1
    f1 = [2 * cm[i, i] / max(1, cm[i].sum() + cm[:, i].sum()) for i in range(3)]
    n, k = len(truth), int(np.trace(cm))
    return dict(n=n, accuracy=k / n if n else None, accuracy_ci95=wilson(k, n), macro_f1=float(np.mean(f1)),
                per_class_f1=dict(zip(LABELS, map(float, f1))), confusion=cm.tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="model"); ap.add_argument("--labels", required=True)
    ap.add_argument("--images", required=True); ap.add_argument("--out", default="results_real")
    ap.add_argument("--split", default=None); ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    g = GentleCameraGuide.load(a.model, device=a.device)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = [r for r in csv.DictReader(open(a.labels, encoding="utf-8")) if r["label_final"] in LABELS
            and (a.split is None or r.get("split") == a.split)]
    trace = []
    for r in rows:
        res = g.analyze((Path(a.images) / r["file"]).read_bytes())
        if res["status"] == "error":
            trace.append({**r, "status": "error", "code": res["code"]}); continue
        cnn = max(res["probabilities"], key=res["probabilities"].get)
        trace.append({**r, "status": res["status"], "hybrid": res.get("label") or "", "cnn": cnn,
                      "rule": res["signals"]["rule_label"], "confidence": res["confidence"]})
    ok = [t for t in trace if t["status"] != "error"]
    truth = [t["label_final"] for t in ok]
    cls = [t for t in ok if t["status"] == "classified"]
    report = dict(
        n_rows=len(rows), n_errors=len(trace) - len(ok),
        cnn=scores(truth, [t["cnn"] for t in ok]), rule=scores(truth, [t["rule"] for t in ok]),
        hybrid_coverage=len(cls) / max(1, len(ok)),
        hybrid_selective=scores([t["label_final"] for t in cls], [t["hybrid"] for t in cls]) if cls else None,
        false_alarm_usable=sum(t["label_final"] == "usable" and t["hybrid"] not in ("", "usable") for t in ok)
        / max(1, sum(t["label_final"] == "usable" for t in ok)),
        by_phone={k: Counter((t["label_final"] == t["cnn"]) for t in ok if t.get("phone") == k).get(True, 0)
                  / max(1, sum(t.get("phone") == k for t in ok)) for k in {t.get("phone") for t in ok}},
    )
    with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for t in trace for k in t})); w.writeheader(); w.writerows(trace)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("n_rows", "hybrid_coverage", "false_alarm_usable")}, indent=2))


if __name__ == "__main__":
    main()
