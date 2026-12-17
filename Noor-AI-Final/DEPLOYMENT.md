# Noor AI – Deployment guide (v0.2, real models)

This guide covers three ways to run Noor AI with the team's trained models, from the one that is
verified to the ones that are prepared but not yet tested.

| Option | Status on 15 Dec 2026 |
| --- | --- |
| A. Windows laptop with the scripts (`SETUP_NOOR`, `START_NOOR`, `STOP_NOOR`) | **Verified** on the MSI laptop: 10/10 real-model checks, browser screenshots |
| B. Manual start on any Windows/Linux machine (three Python environments) | Same code path as A; commands below |
| C. Docker Compose | Files written and `docker compose config` validated; **images not built yet** (Docker Hub was not reachable from the build machine) |

Nothing here publishes the site to the internet. Do not expose it publicly until model/video licensing,
hosting permission and privacy requirements are confirmed (see "Before any public hosting").

---

## 1. Architecture

```
browser ──HTTPS/HTTP──> Noor server  (python -m app.server, port 8000, one origin: website + /api)
                         ├─ in process: vision (Zahraa), camera guide (Nour), STT + intent (Mohammad Saleh),
                         │              sign retrieval (Eman), orchestration
                         ├─ HTTP 127.0.0.1:8101 ─> sign worker  (Mohammed Ali's recogniser, own Python env)
                         └─ HTTP 127.0.0.1:8102 ─> TTS worker   (Khuzama's Arabic XTTS, own Python env)
```

Why workers: the sign recogniser needs MediaPipe/OpenCV versions and XTTS needs Coqui TTS / an older
`transformers`, which conflict with the main environment. Workers accept requests only with the shared
`NOOR_WORKER_TOKEN`, handle one request at a time (429 when busy), and never log request content.

## 2. Hardware measured

MSI laptop, Windows 11, i5-10500H, 15.8 GB RAM, GTX 1650 Max-Q 4 GB, Python 3.12.10, FFmpeg 9.1 (shared):

| Item | Measured |
| --- | --- |
| Start-up (all models ready) | 50–83 s |
| RAM: main server / TTS worker / sign worker | 4.5 GB / 3.1 GB / 0.6 GB (≈ 8.2 GB total) |
| GPU memory (main process peak) | 2.3 GB of 4 GB |
| Scene description (warm) | 0.1–0.6 s; first OCR call 10.8–15.8 s |
| Arabic speech, 17 s of audio | 20–23 s (short reply ≈ 3.5 s) |
| Sign recognition, one clip (first call) | 7.4 s |

An 8 GB RAM machine has **not** been verified; plan for ≥ 12 GB RAM, or disable a module (`NOOR_ENABLE`).

## 3. Option A – Windows scripts (recommended for the demo)

1. Put the delivery folder anywhere under `Downloads` (default: `Downloads\Noor-AI-Final-Delivery`).
2. Double-click `SETUP_NOOR.bat` once. It extracts the ZIP, finds the three Python environments,
   FFmpeg and the model files, checks their SHA-256, and writes `noor.local.json`.
   On another PC set `NOOR_PY_MAIN`, `NOOR_PY_SIGN`, `NOOR_PY_TTS` first (see section 4).
3. Double-click `START_NOOR.bat` – opens http://127.0.0.1:8000 and prints each model's status.
4. `STOP_NOOR.bat` stops exactly the processes START started (process-tree stop, no admin rights).
5. `RUN_REAL_TESTS.bat` – the 10 real-model checks; results in
   `Noor-AI-SIC-Final-Integrated\backend\.work\real_model_results.json`.

If the GPU runs out of memory, edit `noor.local.json`: `"tts_device": "cpu"` (slower speech) or
`"main_device": "cpu"`.

## 4. Option B – manual setup on a new machine

Python 3.12 and FFmpeg (shared build on Windows: `winget install Gyan.FFmpeg.Shared`) are required.

```powershell
cd Noor-AI-SIC-Final-Integrated\backend
# main environment
py -3.12 -m venv ..\..\venv_main
..\..\venv_main\Scripts\python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
..\..\venv_main\Scripts\python -m pip install -r requirements-models.txt
# sign worker environment
py -3.12 -m venv ..\..\venv_sign_rec
..\..\venv_sign_rec\Scripts\python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
..\..\venv_sign_rec\Scripts\python -m pip install -r workers\requirements-sign.txt
# TTS worker environment
py -3.12 -m venv ..\..\venv_tts
..\..\venv_tts\Scripts\python -m pip install torch==2.14.1 torchaudio --index-url https://download.pytorch.org/whl/cu126
..\..\venv_tts\Scripts\python -m pip install -r workers\requirements-tts.txt
```

Model files (not in the ZIP – see `Noor-AI-Model-Assets\README.md`):
- `mobileclip2_b.ts` → `backend\components\vision\models\`
- XTTS `model.pth` + `config.json` + `vocab.json` → any folder, set `NOOR_TTS_MODEL_DIR`
- Hugging Face cache: `mobiuslabsgmbh/faster-whisper-large-v3-turbo` (GPU) or `Systran/faster-whisper-small`
  (CPU), `intfloat/multilingual-e5-base`, `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.
  Download once with internet, then run with `HF_HUB_OFFLINE=1`.

Start (three terminals, from `backend`, same `NOOR_WORKER_TOKEN` in all three):

```powershell
$env:NOOR_WORKER_TOKEN = 'a-long-random-string'
..\..\venv_sign_rec\Scripts\python workers\sign_worker.py
..\..\venv_tts\Scripts\python workers\tts_worker.py          # needs NOOR_TTS_MODEL_DIR
$env:NOOR_MODE='model'; $env:HF_HUB_OFFLINE='1'; ..\..\venv_main\Scripts\python -m app.server
```

All settings: `backend\.env.example`.

## 5. Option C – Docker Compose (prepared, not yet built)

```bash
cp .env.example .env          # set NOOR_WORKER_TOKEN and NOOR_MODEL_ASSETS
docker compose up --build     # site on http://127.0.0.1:8000
```

- `deploy/Dockerfile.backend` builds the React app in a Node stage and serves it from the Python image;
  `--build-arg NOOR_MODELS=0` gives a small mock-only image.
- Images use CPU PyTorch by default (`TORCH_INDEX`), run as a non-root user, the backend container is
  read-only with tmpfs for temporary media, and only the backend publishes a port (127.0.0.1 only).
- Weights are mounted read-only from `Noor-AI-Model-Assets` (`/models`); they are not baked into images.
- The Hugging Face cache must be placed under `Noor-AI-Model-Assets/huggingface` for offline start.
- Status: `docker compose config` passes; the images themselves have not been built or run.

## 6. Configuration and security

| Setting | Default | Purpose |
| --- | --- | --- |
| `NOOR_MODE` | `model` (server) | `mock` for demos without models |
| `NOOR_ENABLE` | all 7 modules | disable a module cleanly (it reports `unavailable`) |
| `NOOR_HOST` / `NOOR_PORT` | 127.0.0.1 / 8000 | bind address |
| `NOOR_ALLOWED_HOSTS` | 127.0.0.1,localhost | Host-header allow-list |
| `NOOR_PUBLIC_ORIGINS` | empty | extra browser origins allowed to POST (e.g. your HTTPS domain) |
| `NOOR_POSTS_PER_MINUTE` | 120 | global POST budget (429 above it) |
| `NOOR_CORS_ORIGINS` | empty | only for the split Vite dev setup |
| `NOOR_*_SECONDS` | 60/80/80/60 | inference / assistant / synthesis / sign time limits |
| `NOOR_WORKER_TOKEN` | per-run random (scripts) | backend ↔ worker secret |

Built-in protections (inherited from the original site and kept): strict request validation and size
limits, FFmpeg-validated H.264 MP4 (≤ 5 s), PCM16 WAV (≤ 10 s), JPEG/PNG ≤ 4096 px, CSP and security
headers, same-origin POST check, Host allow-list, no API docs in production, no request logging,
temporary media deleted after each request. Health: `GET /api/health` (per-model status) and
`GET /api/ready` (200 only when everything is ready – use it for load-balancer readiness).

## 7. Before any public hosting (not done)

1. Confirm licences: XTTS checkpoint (non-commercial CPML), ASL video clips, YOLO/MobileCLIP weights.
2. Put HTTPS and access control (login or IP allow-list) in front; set `NOOR_ALLOWED_HOSTS` and
   `NOOR_PUBLIC_ORIGINS` to the real domain; keep the server itself on 127.0.0.1 behind the proxy.
3. Write a privacy notice: camera frames, microphone audio and sign videos are processed and not stored.
4. Check GPU/RAM of the host against section 2; one request per model at a time (queue → 429/503).
5. No paid hosting, domain or billing has been set up – that needs the team's explicit approval.

## 8. Troubleshooting

| Symptom | Cause / fix |
| --- | --- |
| `sign` or `tts` shows `unavailable` / `worker_unreachable` | worker not running or different token – see `logs\*_worker.err.log` |
| Sign upload says “unreadable video” | not H.264 MP4 ≤ 5 s; the server log shows FFmpeg's reason |
| CUDA out of memory | set `tts_device` (or `main_device`) to `cpu` in `noor.local.json` |
| Very slow first answer | models warm up on the first call (OCR ~16 s, sign ~7 s) |
| Port already in use | `STOP_NOOR.bat`, or close the program using 8000/8101/8102 |
