# Noor AI – Vision part: from zero to a working assistant

Object, obstacle and distance detection for blind users (doors, stairs, cars, people, potholes …),
connected to `stt_model.py` (speech → intent) and `hybrid_responder.py` (intent + scene → Arabic reply).

```
microphone → stt_model.py ─ intent + entities ─┐
camera ────────────────────────────────────────┼→ noor_vision.py ─ scene JSON ─→ hybrid_responder.py ─→ Arabic reply → speaker
                       hazard monitor (every 1 s, no voice command) ─┘
noor_app.py runs all of this.  vision_api.py = the same vision part as a web API for the backend.
```

## The 6 functions from the CV spec

| Intent (from the NLU) | What `noor_vision.py` does | Models |
|---|---|---|
| `describe_scene` | all objects, nearest first; modes `nearest` / `count` / `identify`; caption | trained YOLOE-26n + Depth Anything V2 + BLIP |
| `check_color` | finds the named object (or the one in the centre, or the centre of the frame), colour inside its mask | YOLOE-26n (seg) + OpenCV |
| `read_text` | Arabic + English OCR, image-quality check, enhance-and-retry, clear "no text" | EasyOCR or PaddleOCR |
| `check_distance` | metres to the object / to the wall ahead (metric depth only, else near/far) | YOLOE-26n + Depth Anything V2 Metric |
| `find_object` | found / not found, 5 directions (left … right), distance | YOLOE-26n (+ zero-shot for untrained objects) |
| `check_obstacles` | walking-path check, or "is there X ahead?" for a named object | YOLOE-26n + depth |

Fields `hybrid_responder.py` reads (always present): `objects[]` with `label, label_ar, distance_m, direction, in_path, conf, color_ar`,
plus `clear_ahead_m`, `path_clear`, `text`. Full contract: `VISION_CONTRACT.md` (project doc).

## Files

| File | Who | What |
|---|---|---|
| `noor-v8-train-yoloe26n.ipynb` | CV (us) | trains YOLOE-26n on COCO + Open Images + obstacles-dataset (+ pothole dataset) on Kaggle |
| `noor_vision.py` | CV (us) | the vision module (6 functions) |
| `vision_api.py` | CV (us) | FastAPI: `POST /vision/process`, `POST /vision/{intent}`, `GET /health` |
| `noor_app.py` | CV (us) | runs STT + vision + responder together (text test, or live mic + camera) |
| `test_noor.py` | CV (us) | asks all 6 functions about every photo in a folder, prints the spoken replies |
| `compare_ocr.py` | CV (us) | EasyOCR vs PaddleOCR on your photos → which `read_text` engine to use |
| `hybrid_responder.py` | teammate | **2 small changes**: entity labels (3 lines) + `check_obstacles` answers a named object (8 lines) |
| `stt_model.py` | teammate | **1 change**: `"حيط": "wall"` |

---

## Step 0 – Prepare your PC (once)

1. Install **Python 3.12** (3.14 gives a `torch.jit.load` warning and PaddlePaddle may not support it).
2. In a folder with all the files:
   ```powershell
   py -3.12 -m venv venv
   venv\Scripts\activate
   # NVIDIA GPU only: install CUDA PyTorch first from pytorch.org (10x faster depth + OCR)
   pip install -r requirements.txt
   ```
3. Optional: `pip install paddlepaddle paddleocr` (PaddleOCR engine), Ollama + `ollama pull qwen3:1.7b` (small talk).

## Step 1 – Train the detector on Kaggle (or reuse your v7 model)

Your **v7 model is already good** (valid mAP50 0.588, stairs 0.755, door 0.599, false doors on vehicles 1.9 %). v8 adds human-labelled potholes.

1. Kaggle → New Notebook → upload `noor-v8-train-yoloe26n.ipynb`.
2. Settings: **GPU T4**, **Internet on**.
3. *Add Input* → `idrisskh/obstacles-dataset`.
4. Optional (better potholes): Roboflow Universe → *Pothole* dataset (665 images) → Download → format **YOLOv8** → upload as a Kaggle dataset → *Add Input* → set
   `EXTRA_DIRS = ["/kaggle/input/<your-pothole-dataset>"]`.
5. Run once with `QUICK_RUN = True` (~40 min) to catch problems, then `QUICK_RUN = False` with **Save & Run All** (~5–8 h).
6. Check the label previews (cell "Visual check") and the tables: per-class mAP, *trained vs zero-shot*, *false stairs/door*.
7. Output tab → download `noor_v8_model.zip` → put `noor_yoloe26n.pt` + `noor_classes.json` next to the `.py` files.

## Step 2 – Test the 6 functions on your photos

Take 10–20 photos with the phone **at chest height**: a room with chairs/table/door, stairs (top and bottom), a street, a sign with Arabic text.
```powershell
$env:HF_HUB_OFFLINE=1          # after the first run: start faster, work offline
python test_noor.py photos\ --weights noor_yoloe26n.pt
python test_noor.py photos\ --weights noor_yoloe26n.pt --depth metric_outdoor     # street photos
```
Write down wrong replies (photo + question): that list decides what to fix next.

## Step 3 – Choose the OCR engine

Put sign / label photos in `ocr_photos\`, each with a `.txt` holding the exact text, then:
```powershell
python compare_ocr.py ocr_photos
```
It prints the accuracy (CER, lower = better) and the recommended `ocr_engine` + `ocr_fix_rtl` setting. Use it with `--ocr paddle` / `--ocr easyocr`.

## Step 4 – Run the full assistant

```powershell
python noor_app.py --weights noor_yoloe26n.pt --text "وين الباب" --image door.jpg      # one question, one photo
python noor_app.py --weights noor_yoloe26n.pt --text-loop --image door.jpg           # type many questions
python noor_app.py --weights noor_yoloe26n.pt --camera 0 --tts                       # live: mic + webcam + voice
python noor_app.py --weights noor_yoloe26n.pt --camera 0 --tts --llm auto            # + small talk via Ollama
```
After changing `stt_model.py` run `python stt_model.py --train` once.

## Step 5 – Give the backend the API

```powershell
$env:NOOR_WEIGHTS="noor_yoloe26n.pt"; $env:NOOR_OCR="easyocr"; $env:NOOR_DEPTH_MODE="metric_indoor"
uvicorn vision_api:app --host 0.0.0.0 --port 8000
```
Open http://localhost:8000/docs → `POST /vision/process` (image + payload = `IntentResult.to_dict()`).

## Step 6 – Validate distances (before trusting metres)

Photograph a door / wall / chair at **1, 2, 3, 4 m** (tape measure). Compare with `check_distance`.
Until then the JSON says `distance_source: "metric_depth_unvalidated"`.

## Speed (your CPU, measured)

| Step | Time |
|---|---|
| detection (trained YOLOE-26n) | ~60–70 ms |
| depth (Depth Anything V2 Small, CPU) | ~1–1.8 s → NVIDIA GPU or `--depth none` (near/far only) |
| `read_text` (EasyOCR, CPU) | ~2–3 s, up to ~15 s on big blurry photos (second pass) |

## Known limits
- Accuracy numbers come from web photos; only your own phone photos tell the real accuracy.
- Fence / pothole have few training boxes (v7); v8 + the pothole dataset improves pothole.
- Assistive aid, not an independent navigation safety system.
