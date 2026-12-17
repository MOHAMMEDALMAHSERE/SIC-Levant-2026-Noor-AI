"""Cloud-side analysis on the regenerated BSDS300 evaluation set.
Selection uses ONLY the validation split; test is evaluated once with frozen settings.
Probes are graded synthetic degradations of TEST originals, reported (not used for tuning)."""
import csv, json, sys, random, math
from pathlib import Path
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

RT = Path("/home/claude/gcg/run_train"); IMP = Path("/home/claude/gcg/improved")
sys.path.insert(0, str(RT)); sys.path.insert(0, str(IMP))
import torch
torch.set_num_threads(2)
from src.inference import Guide
from src.prepare import motion
import gentle_camera_guide as gcg
from gentle_camera_guide.core import quality_features, tensor_input

OUT = Path("/home/claude/gcg/analysis/out"); OUT.mkdir(parents=True, exist_ok=True)
L = ["usable", "blurry", "too_dark"]
rows = list(csv.DictReader(open(RT / "data/splits/bsds/manifest.csv")))
PRIV = Path("/home/claude/gcg/extracted/GCG-private-results-v0.2.0")
base = json.load(open(PRIV / "results/bsds/baseline_combined/settings.json"))
DARK, BLUR = base["dark_threshold"], base["blur_threshold"]
VETO = 72.0

models = {s: Guide(PRIV / f"models/bsds/{s}/best.pt") for s in ("head", "partial")}


def logits(stage, im):
    x = torch.from_numpy(tensor_input(im))
    with torch.inference_mode():
        return models[stage].model(x)[0].numpy().astype(np.float64)


def softmax(z, T=1.0):
    z = np.asarray(z) / T; e = np.exp(z - z.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)


def rule(b, s):
    return 2 if b < DARK else (1 if s < BLUR else 0)


def metrics(t, p):
    t, p = np.asarray(t), np.asarray(p)
    cm = np.zeros((3, 3), int)
    for a, b in zip(t, p): cm[a, b] += 1
    f1 = [2 * cm[i, i] / max(1, cm[i].sum() + cm[:, i].sum()) for i in range(3)]
    return dict(n=int(len(t)), accuracy=float((t == p).mean()) if len(t) else None, macro_f1=float(np.mean(f1)),
                f1=dict(zip(L, map(float, f1))), confusion=cm.tolist())


def ece(probs, t, bins=10):
    conf, pred = probs.max(1), probs.argmax(1); t = np.asarray(t); e = 0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any(): e += m.mean() * abs((pred[m] == t[m]).mean() - conf[m].mean())
    return float(e)


def decide(z, b, s, T, tau, veto=True, agree=True):
    p = softmax(z, T)
    if veto and b >= VETO:
        p = p.copy(); p[2] = 0; p /= p.sum()
    k = int(p.argmax()); r = rule(b, s)
    ok = p[k] >= tau and (r == k or not agree)
    return k, ok, float(p[k])


# ---- per-image features & logits for all splits
feat = {}
for r in rows:
    im = Image.open(RT / r["path"]).convert("RGB")
    b, s = quality_features(im)
    feat[r["path"]] = dict(split=r["split"], y=L.index(r["label"]), kind=r["kind"], b=b, s=s,
                           head=logits("head", im).tolist(), partial=logits("partial", im).tolist())
json.dump(feat, open(OUT / "features_logits.json", "w"))
S = {sp: [v for v in feat.values() if v["split"] == sp] for sp in ("train", "val", "test")}

# ---- temperature on validation (partial) by NLL grid
val = S["val"]; zv = np.array([v["partial"] for v in val]); yv = np.array([v["y"] for v in val])
grid = np.exp(np.linspace(np.log(0.25), np.log(8), 200))
nll = [-np.log(softmax(zv, T)[np.arange(len(yv)), yv] + 1e-12).mean() for T in grid]
T_FIT = float(grid[int(np.argmin(nll))])
T = 1.0  # fitted T<1 sharpens on a tiny, perfectly separated synthetic val set; not applied (see report)

# ---- tau on validation: maximise coverage subject to 100% selective accuracy; ties -> larger tau
taus = np.round(np.arange(0.50, 0.991, 0.01), 2); best = None
for tau in taus:
    d = [decide(v["partial"], v["b"], v["s"], T, tau) for v in val]
    cov = np.mean([ok for _, ok, _ in d])
    acc = np.mean([k == v["y"] for (k, ok, _), v in zip(d, val) if ok]) if cov else 0
    if acc >= 1.0 and (best is None or cov >= best[1]): best = (float(tau), float(cov))
tau_val = best[0] if best else 0.8
TAU = max(0.80, tau_val)  # validation is tiny/synthetic; never go below the conservative prior 0.80

# veto sanity on train+val: max brightness of any too_dark sample and min brightness of usable
tv = S["train"] + S["val"]
veto_check = dict(max_too_dark_brightness=max(v["b"] for v in tv if v["y"] == 2),
                  min_usable_brightness=min(v["b"] for v in tv if v["y"] == 0), veto=VETO)

# ---- frozen evaluation on test
te = S["test"]; yt = [v["y"] for v in te]; res = {}
for st in ("head", "partial"):
    P = softmax(np.array([v[st] for v in te]))
    res[f"cnn_{st}"] = metrics(yt, P.argmax(1)); res[f"cnn_{st}"]["ece_T1"] = ece(P, yt)
Pt = softmax(np.array([v["partial"] for v in te]), T)
res["cnn_partial"]["ece_temperature"] = ece(Pt, yt)
res["rule_combined"] = metrics(yt, [rule(v["b"], v["s"]) for v in te])
dv = [decide(v["partial"], v["b"], v["s"], T, 0.0, agree=False) for v in te]
res["cnn_partial_with_veto"] = metrics(yt, [k for k, _, _ in dv])
d = [decide(v["partial"], v["b"], v["s"], T, TAU) for v in te]
cl = [(k, v["y"]) for (k, ok, _), v in zip(d, te) if ok]
res["hybrid_v030"] = dict(coverage=len(cl) / len(te), n_classified=len(cl),
                          selective=metrics([y for _, y in cl], [k for k, _ in cl]),
                          uncertain_true_labels=dict(zip(L, np.bincount([v["y"] for (k, ok, _), v in zip(d, te) if not ok], minlength=3).tolist())))
sweep = []
for tau in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
    dd = [decide(v["partial"], v["b"], v["s"], T, tau) for v in te]
    c = [(k == v["y"]) for (k, ok, _), v in zip(dd, te) if ok]
    sweep.append(dict(tau=tau, coverage=len(c) / len(te), selective_accuracy=float(np.mean(c))))
res["tau_sweep_test_reporting_only"] = sweep
errs = [dict(path=p, label=L[v["y"]], kind=v["kind"], cnn=L[int(np.argmax(v["partial"]))],
             conf=float(softmax(np.array(v["partial"])).max()), rule=L[rule(v["b"], v["s"])], b=v["b"], s=v["s"])
        for p, v in feat.items() if v["split"] == "test" and (int(np.argmax(v["partial"])) != v["y"] or rule(v["b"], v["s"]) != v["y"])]

# ---- robustness probes on TEST originals (graded, deterministic)
origs = [p for p, v in feat.items() if v["split"] == "test" and v["kind"] == "original"]
rng = np.random.default_rng(2026)


def probes(im):
    yield "clean", "usable", im
    for sg in (0.5, 1.0, 1.5, 2.0, 3.0): yield f"gauss_sigma{sg}", "blurry" if sg >= 2 else "mild", im.filter(ImageFilter.GaussianBlur(sg))
    for ln in (5, 9, 15, 25): yield f"motion_len{ln}", "blurry" if ln >= 9 else "mild", motion(im, ln, ln % 2)
    for g in (0.7, 0.5, 0.35, 0.25, 0.15): yield f"gain{g}", "too_dark" if g <= 0.25 else "dim", ImageEnhance.Brightness(im).enhance(g)
    a = np.asarray(ImageEnhance.Brightness(im).enhance(0.2), np.float32)
    yield "lowlight_noise", "too_dark", Image.fromarray(np.clip(a + rng.normal(0, 6, a.shape), 0, 255).astype(np.uint8))
    import io
    for q in (40, 15):
        bb = io.BytesIO(); im.save(bb, "JPEG", quality=q); yield f"jpeg_q{q}", "usable", Image.open(bb).convert("RGB")
    yield "overexposed_1.8", "usable", ImageEnhance.Brightness(im).enhance(1.8)
    w, h = im.size; yield "downup_0.5", "usable", im.resize((w // 2, h // 2)).resize((w, h), Image.BILINEAR)
    a = np.asarray(im, np.float32); yield "sensor_noise8", "usable", Image.fromarray(np.clip(a + rng.normal(0, 8, a.shape), 0, 255).astype(np.uint8))


probe_tab = {}
for p in origs:
    im = Image.open(RT / p).convert("RGB")
    for name, exp, x in probes(im):
        b, s = quality_features(x); z = logits("partial", x)
        k, ok, c = decide(z, b, s, T, TAU)
        e = probe_tab.setdefault(name, dict(expected=exp, n=0, cnn=[0, 0, 0], rule=[0, 0, 0], hybrid=[0, 0, 0, 0], conf=[]))
        e["n"] += 1; e["cnn"][int(np.argmax(z))] += 1; e["rule"][rule(b, s)] += 1
        e["hybrid"][k if ok else 3] += 1; e["conf"].append(float(softmax(z).max()))
for e in probe_tab.values():
    e["cnn_mean_conf"] = float(np.mean(e.pop("conf")))

json.dump(dict(temperature=T, temperature_fit_on_val=T_FIT, tau_from_val=tau_val, tau_used=TAU, veto_check=veto_check, test=res,
               test_errors=errs, probes=probe_tab, labels=L + ["uncertain"]), open(OUT / "analysis.json", "w"), indent=2)
print("T", T, "tau_val", tau_val, "TAU", TAU, veto_check)
for k, v in res.items():
    print(k, {kk: v[kk] for kk in ("accuracy", "macro_f1", "coverage") if kk in v})
print("hybrid selective", res["hybrid_v030"]["selective"]["accuracy"])
for n, e in probe_tab.items():
    print(f"{n:16s} exp={e['expected']:8s} cnn={e['cnn']} rule={e['rule']} hyb={e['hybrid']} conf={e['cnn_mean_conf']:.2f}")
