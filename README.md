# XTTS Arabic Finetuned — Voice Cloning (Handoff Package)

Fine-tuned **XTTS** on real Arabic speech data from Hugging Face.
Supports **voice cloning** with emotional tone and dialect control.

>  **The model is already delivered.** All handoff files are prepared and available on Google Drive.

>  **Blind-path models are also integrated and delivered** in the same location, handed off to our colleague for integration.

---

## 📦 Handoff Package (Google Drive)

**Download here:**
👉 [Google Drive — Handoff Package](https://drive.google.com/drive/folders/1xH4_lunx86fM2i0ZQMrSaIvQa99VGhur?usp=sharing)

The `handoff_package/` folder contains everything needed to run the model:

| File / Folder | Description |
|---|---|
| `model/model.pth` | Fine-tuned weights (~2GB, slim, no optimizer state) |
| `model/config.json` | XTTS configuration |
| `model/vocab.json` | Model vocabulary |
| `refs/` | Reference audio clips for voice cloning |
| `samples/` | Sample generated audio |
| `tts_inference.py` | Python inference script (`ArabicEmotionalTTS` class) |
| `requirements.txt` | Python dependencies |
| `checksums.txt` | SHA-256 checksum for `model.pth` |
| `README.md` | This file |

---

##  Blind-Path Models (Integrated & Delivered)

The **blind-path (Blind Assistance Path) models** have also been linked and delivered in the same Google Drive location, and handed off to our colleague for integration into the full system.

These include the vision and navigation components used by the blind-assistance path:

- `noor_vision.py` — vision module
- `vision_api.py` — vision API
- `frame_tracker.py` — frame tracking
- `yoloe-26n-seg.pt` — YOLOE segmentation model
- `noor_yoloe26n.pt` — YOLOE model (Noor variant)
- `noor_classes.json` — class labels
- `noor-v8-train-yoloe26n.ipynb` — training notebook

> 🔗 All of the above are available in the same Drive folder:
> [Google Drive — Handoff Package](https://drive.google.com/drive/folders/1xH4_lunx86fM2i0ZQMrSaIvQa99VGhur?usp=sharing)

