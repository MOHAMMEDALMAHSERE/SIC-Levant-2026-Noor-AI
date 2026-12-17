"""
Noor-AI | Computer Vision | Intent: read_text  (PaddleOCR version)

- OCR: PaddleOCR 3.x (PP-OCRv5), Arabic + English
- If the image is blurry / dark / low-contrast / small, or the first OCR pass is
  weak, the image is enhanced (upscale, denoise, contrast, sharpen) and OCR is
  re-run. The better of the two results is returned.
- Output: unified JSON for the Backend / NLP.

Install:
    pip install paddlepaddle paddleocr fastapi uvicorn python-multipart opencv-python-headless
Run API:
    uvicorn read_text_paddle:app --host 0.0.0.0 --port 8000
"""

import cv2
import numpy as np
from paddleocr import PaddleOCR
from fastapi import FastAPI, File, Form, UploadFile

# ---------------- Settings ----------------
MIN_CONFIDENCE = 0.50    # lines below this are treated as unclear and dropped
GOOD_ENOUGH = 0.85       # if avg confidence >= this and image is fine, skip enhancement
BLUR_THRESHOLD = 100.0   # Laplacian variance below this = blurry
DARK_THRESHOLD = 60      # mean brightness below this = too dark
LOW_CONTRAST = 40        # gray std below this = low contrast
MIN_SIDE = 1000          # upscale if the shorter side is smaller than this (px)
MAX_SCALE = 3.0

# Extra PaddleOCR steps (more accurate on rotated/curved text, but slower).
# Set any of them to False to speed things up.
USE_DOC_ORIENTATION = True       # fixes images rotated 90/180 degrees
USE_DOC_UNWARPING = True         # flattens curved / tilted paper (slowest)
USE_TEXTLINE_ORIENTATION = True  # fixes upside-down text lines

# ---------------- Load models once ----------------
def _make_reader(lang: str) -> PaddleOCR:
    return PaddleOCR(
        lang=lang,
        use_doc_orientation_classify=USE_DOC_ORIENTATION,
        use_doc_unwarping=USE_DOC_UNWARPING,
        use_textline_orientation=USE_TEXTLINE_ORIENTATION,
    )

READERS = [_make_reader("ar"), _make_reader("en")]  # Arabic + English


# ---------------- Image quality & enhancement ----------------
def analyze_quality(img: np.ndarray) -> dict:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    contrast = float(gray.std())
    h, w = gray.shape
    return {
        "blur_score": round(blur, 1),
        "brightness": round(brightness, 1),
        "contrast": round(contrast, 1),
        "is_blurry": blur < BLUR_THRESHOLD,
        "is_dark": brightness < DARK_THRESHOLD,
        "is_low_contrast": contrast < LOW_CONTRAST,
        "is_small": min(h, w) < MIN_SIDE,
    }


def enhance_image(img: np.ndarray):
    """Returns (enhanced_image, scale_factor)."""
    scale = 1.0
    h, w = img.shape[:2]
    if min(h, w) < MIN_SIDE:
        scale = min(MAX_SCALE, MIN_SIDE / min(h, w))
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # Remove noise but keep edges
    img = cv2.bilateralFilter(img, 7, 50, 50)

    # Improve local contrast / lighting (CLAHE on lightness channel)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(l)
    img = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

    # Sharpen (unsharp mask)
    soft = cv2.GaussianBlur(img, (0, 0), 3)
    img = cv2.addWeighted(img, 1.6, soft, -0.6, 0)

    return img, scale


# ---------------- OCR helpers ----------------
def _iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _run_ocr(img: np.ndarray, scale: float = 1.0) -> list:
    """Run all readers, drop weak lines, remove duplicates, sort top to bottom."""
    items = []
    for reader in READERS:
        for res in reader.predict(img):
            texts = res.get("rec_texts", [])
            scores = res.get("rec_scores", [])
            polys = res.get("rec_polys", [])
            for text, conf, poly in zip(texts, scores, polys):
                text = str(text).strip()
                if not text or float(conf) < MIN_CONFIDENCE:
                    continue
                pts = (np.array(poly, dtype=float) / scale)  # back to original coords
                box = [pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()]
                items.append({
                    "text": text,
                    "confidence": round(float(conf), 3),
                    "bbox": [[int(x), int(y)] for x, y in pts],
                    "_box": box,
                })

    # Same region read by both Arabic and English readers -> keep the more confident one
    items.sort(key=lambda d: d["confidence"], reverse=True)
    kept = []
    for it in items:
        if all(_iou(it["_box"], k["_box"]) < 0.5 for k in kept):
            kept.append(it)

    kept.sort(key=lambda d: (d["_box"][1] + d["_box"][3]) / 2)  # top to bottom
    for k in kept:
        k.pop("_box")
    return kept


def _mass(lines: list) -> float:
    return sum(l["confidence"] for l in lines)


# ---------------- Main function ----------------
def read_text(image: np.ndarray) -> dict:
    """image: BGR image (OpenCV format). Returns the unified result."""
    quality = analyze_quality(image)
    needs_help = (quality["is_blurry"] or quality["is_dark"]
                  or quality["is_low_contrast"] or quality["is_small"])

    lines = _run_ocr(image)
    avg = _mass(lines) / len(lines) if lines else 0.0
    enhanced_used = False

    # Second pass on an enhanced image when the image is poor or the first result is weak
    if needs_help and (not lines or avg < GOOD_ENOUGH):
        enhanced, scale = enhance_image(image)
        lines2 = _run_ocr(enhanced, scale)
        if _mass(lines2) > _mass(lines):
            lines, enhanced_used = lines2, True

    if not lines:
        return {
            "intent": "read_text",
            "status": "no_text_found",
            "text": "",
            "lines": [],
            "enhanced": enhanced_used,
            "image_quality": quality,
            "message": "No clear text was detected in the image.",
        }

    return {
        "intent": "read_text",
        "status": "success",
        "text": " ".join(l["text"] for l in lines),
        "lines": lines,
        "enhanced": enhanced_used,
        "image_quality": quality,
        "message": f"Detected {len(lines)} line(s) of text.",
    }


# ---------------- FastAPI integration ----------------
app = FastAPI(title="Noor-AI Vision Module")


@app.post("/vision/read_text")
async def read_text_endpoint(
    image: UploadFile = File(...),
    intent: str = Form("read_text"),
    entities: str = Form("{}"),  # sent by NLP; not needed for read_text
):
    data = await image.read()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return {"intent": "read_text", "status": "error", "text": "",
                "lines": [], "message": "Invalid image."}
    return read_text(img)
