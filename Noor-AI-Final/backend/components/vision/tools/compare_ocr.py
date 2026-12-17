"""Compare EasyOCR vs PaddleOCR on YOUR photos, to choose VisionConfig.ocr_engine for read_text.

Folder layout:
    ocr_photos/
        sign1.jpg      (+ optional sign1.txt with the exact text written in the photo -> accuracy is computed)
        label2.png     (+ optional label2.txt)
        ...

Run:
    python compare_ocr.py ocr_photos
    python compare_ocr.py ocr_photos --engines easyocr          # only one engine

Output: one row per photo and engine (text, time) + a summary.
With .txt ground truth it also prints CER (character error rate, lower = better) and checks whether the
engine returns Arabic in the right letter order (if "flipped" scores better, set ocr_fix_rtl[engine]=True).
"""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import cv2

import noor_vision as nv

IMG_EXT = {".jpg", ".jpeg", ".jfif", ".png", ".bmp", ".webp"}


def norm(t: str) -> str:
    t = re.sub(r"[ً-ْـ]", "", t or "")                    # tashkeel + tatweel
    t = re.sub("[إأآٱ]", "ا", t).replace("ى", "ي").replace("ة", "ه")
    return re.sub(r"\s+", " ", t).strip().lower()


def cer(ref: str, hyp: str) -> float:
    r, h = norm(ref), norm(hyp)
    if not r:
        return 0.0 if not h else 1.0
    d = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, hc in enumerate(h, 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (rc != hc))
            prev, d[j] = d[j], cur
    return d[len(h)] / len(r)


def flip_arabic(text: str) -> str:
    """The same text with Arabic runs reversed (what ocr_fix_rtl=True would produce)."""
    return nv.visual_to_logical(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--engines", nargs="+", default=["easyocr", "paddle"])
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    files = sorted(p for p in Path(a.folder).iterdir() if p.suffix.lower() in IMG_EXT)
    if not files:
        raise SystemExit(f"no images in {a.folder}")
    device = "cpu" if a.cpu else nv._device(None)
    summary = {}
    for engine in a.engines:
        cfg = nv.VisionConfig(ocr_engine=engine, ocr_fix_rtl={"easyocr": False, "paddle": False})   # raw order
        try:
            t0 = time.time()
            reader = nv.TextReader(cfg, device)
            print(f"\n=== {engine}: loaded in {time.time() - t0:.1f}s ===")
        except Exception as e:
            print(f"\n=== {engine}: NOT AVAILABLE ({type(e).__name__}: {e}) ===")
            continue
        reader.read(cv2.imread(str(files[0])))                                     # warm-up
        times, cers_raw, cers_flip, found = [], [], [], 0
        for p in files:
            img = cv2.imread(str(p))
            if img is None:
                continue
            t = time.time()
            out = reader.read(img)
            ms = (time.time() - t) * 1000
            times.append(ms); found += bool(out["lines"])
            gt_file = p.with_suffix(".txt")
            extra = ""
            if gt_file.exists():
                gt = gt_file.read_text(encoding="utf-8")
                flipped = " ".join(flip_arabic(l["text"]) if l["script"] == "arabic" else l["text"] for l in out["lines"])
                c_raw, c_flip = cer(gt, out["text"]), cer(gt, flipped)
                cers_raw.append(c_raw); cers_flip.append(c_flip)
                extra = f" | CER raw={c_raw:.2f} flipped={c_flip:.2f}"
            print(f"{p.name:28} {ms:7.0f} ms enhanced={out['enhanced']!s:5} -> {out['text'][:90]!r}{extra}")
        s = {"photos": len(times), "with_text": found, "mean_ms": round(sum(times) / max(len(times), 1))}
        if cers_raw:
            s["CER_raw"] = round(sum(cers_raw) / len(cers_raw), 3)
            s["CER_flipped"] = round(sum(cers_flip) / len(cers_flip), 3)
            s["fix_rtl"] = s["CER_flipped"] < s["CER_raw"]
        summary[engine] = s
    print("\n=== summary ===")
    for e, s in summary.items():
        print(e, s)
    with_gt = {e: s for e, s in summary.items() if "CER_raw" in s}
    if with_gt:
        best = min(with_gt, key=lambda e: min(with_gt[e]["CER_raw"], with_gt[e]["CER_flipped"]))
        fix = with_gt[best]["fix_rtl"]
        print(f"\nRecommended: VisionConfig(ocr_engine='{best}') with ocr_fix_rtl['{best}']={fix}")
    else:
        print("\nAdd .txt files with the true text next to the photos to get an accuracy-based recommendation.")


if __name__ == "__main__":
    main()
