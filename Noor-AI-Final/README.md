# Noor AI

## Project demo

**[Watch the final demo](https://drive.google.com/file/d/18gGnUmjtPSeuMzVrevey93Gqs09NTZds/view?usp=drive_link)** (Google Drive)

## External model assets and integration fixes

**Nour Al Houda Tabaja, AI Systems Engineer and Integration Lead**, tested the team's models, debugged integration issues and prepared the corrected versions for Noor AI. Each team member retains credit for their original model.

**Restricted Google Drive folder for the corrected versions**  
[Fixed models by Nour Al Houda Tabaja](https://drive.google.com/drive/folders/1WE9JWmDs9vpSw0NeOi1RgqZn-FwXueAb?usp=sharing)

Access is restricted to authorized team members, instructors and evaluators. If prompted, request access using your team or school account. The original model licenses apply. The public branch omits the model weights, MediaPipe task, speech classifier, audio samples and videos. References to bundled assets in the setup instructions describe the full local delivery.

Noor AI is a Samsung Innovation Campus 2026 capstone: an Arabic, right-to-left accessibility prototype with sign, speech and visual assistant workflows.

**Version 0.2 (15 Dec 2026): real-model integration.** With `NOOR_MODE=model` the website runs the team's trained models; `NOOR_MODE=mock` keeps the original deterministic demo adapters for development and browser tests.

| Workflow | Real component (owner) |
| --- | --- |
| Sign to text | Isolated ASL-250 sign recogniser (Mohammed Ali), separate worker process |
| Text to sign | Arabic-to-ASL video retrieval, 203 clips (Eman) |
| Assistant: speech | Whisper large-v3-turbo transcription + intent model (Mohammad Saleh) |
| Assistant: vision / OCR | Object detection, direction, Arabic description, EasyOCR (Zahraa; OCR path also Khuzama) |
| Assistant: camera quality | Gentle Camera Guide v0.3.0, advisory only (Nour Al Houda Tabaja) |
| Assistant: voice | Fine-tuned Arabic XTTS-v2 (Khuzama), separate worker process |
| Orchestration, API, website, integration | Nour Al Houda Tabaja (integration lead), with independent technical assistance for cross-component fixes |

Start here: `START_HERE.md` in the delivery folder (Windows scripts), or [DEPLOYMENT.md](DEPLOYMENT.md). Changes: [FINAL_CHANGELOG.md](FINAL_CHANGELOG.md).

## Limits that still apply

- Sign recognition handles **one isolated ASL sign** per clip from a limited vocabulary; it is not continuous signing and not Arabic Sign Language. The Arabic word is a display translation.
- Text-to-sign shows existing ASL clips for the closest available word; clip licensing must be confirmed before any public distribution.
- Vision gives approximate direction and near/far wording only; no metre distances (depth is not calibrated). Not a navigation or safety aid.
- The XTTS checkpoint is under the non-commercial Coqui Public Model License. The browser-voice fallback is labelled and is never presented as the team's model.
- Verified on one Windows 11 laptop (i5-10500H, 16 GB RAM, GTX 1650 4 GB): all models together use about 8.2 GB RAM and 2.3 GB GPU memory. An 8 GB machine has not been verified.
- Recordings and images are processed in memory/temporary folders and not stored.

## Architecture

```text
frontend/  React + TypeScript + Vite + Tailwind CSS
    browser capture -> typed API client -> HTTP /api requests
backend/   FastAPI + Pydantic + Uvicorn
    routes -> media validation -> services/orchestration -> adapters -> mocks (NOOR_MODE=mock)
                                                           -> app/integrations -> team models (NOOR_MODE=model)
backend/components/  the team's verified model packages (unchanged copies)
backend/workers/     sign-recognition and XTTS workers (own Python environments, 127.0.0.1:8101/8102)
deploy/, docker-compose.yml  container build files (written, not yet built - see DEPLOYMENT.md)
    assets/demo.mp4 is a required, small simulated playback fixture
docs/      shared API contracts, architecture and setup documentation
```

Development runs Vite on port 5173 and FastAPI on port 8000. Browser regression tests use the compiled frontend preview on port 4173. The separate single-origin demo serves `frontend/dist-demo/` and FastAPI from port 8000 in one process.

| Endpoint | Purpose |
| --- | --- |
| `GET /api/health` | Liveness and per-model status (ready / loading / unavailable) |
| `GET /api/ready` | 200 only when every enabled model is ready (503 otherwise) |
| `POST /api/sign/recognize` | Validate MP4, recognise one isolated ASL sign |
| `POST /api/sign/lookup` | Arabic text to ordered ASL clips + missing words |
| `POST /api/speech/transcribe` | Validate WAV, Arabic transcription |
| `POST /api/intent/predict` | Intent classification |
| `POST /api/vision/analyze` | Validate JPEG/PNG, detection + Arabic description + camera quality |
| `POST /api/speech/synthesize` | Arabic XTTS speech (WAV); style auto/calm/warning/cheerful/sad |
| `POST /api/assistant/ask` | STT, intent, camera guide, vision/OCR, grounded Arabic reply |

See [backend details](backend/README.md), [frontend details](frontend/README.md), [API client notes](frontend/src/api/README.md), [API contracts](docs/api-contracts-v0.1.md), [API decisions](docs/api-decisions.md), [architecture](docs/architecture.md) and [model-owner questions](docs/model-owner-questions.md). The shared design documents contain historical planning; this README describes the runnable implementation.

## Windows prerequisites

Use a Windows computer with PowerShell, Git for Windows, Python, Node.js/npm and Microsoft Edge. Administrator privileges and global Python package installations are not required by the project commands.

| Tool | Configuration |
| --- | --- |
| Python | Tested with **3.14.6**, 64-bit. Use that version to reproduce this validation. The implementation needs at least 3.12 (`Path.is_junction`); other Python versions have not been validated here. |
| Node.js | Tested with **22.18.0**, npm **10.9.3**. `frontend/package.json` permits `>=22.12.0 <23` or `>=24`; Node 23 is outside its range. |
| FFmpeg | An executable with H.264 decoding is required for sign uploads, full tests and demo startup. The existing decoder tested here reports **4.0**. Provision a decoder separately and verify it; do not copy the old machine's path. |
| Browser | Playwright uses installed Microsoft Edge (`msedge`). Chrome is optional via `PLAYWRIGHT_CHANNEL=chrome`. Camera/microphone features need permission and compatible hardware/codecs. |

Downloads for initial setup need access to the Python package index and npm registry. There are no real-model downloads or API credentials in the mock setup. Do not copy a `.venv` or `node_modules` directory between computers.

## Restore dependencies

Once the private repository exists, authenticate Git with your own GitHub account and replace `YOUR-ACCOUNT` below. Do not put an access token into the URL. Clone into a directory of your choice; the application does not require the original author's user profile path.

```powershell
git clone https://github.com/YOUR-ACCOUNT/Noor-AI-SIC.git
Set-Location .\Noor-AI-SIC
python --version
node --version
npm.cmd --version
```

Create an isolated environment and install the declared dependencies with the tested Windows constraints. `requirements.txt` is the runtime set; `requirements-dev.txt` adds pytest and httpx and also includes the runtime set. The constraints pin the validated dependency versions; they do not include Anaconda's unrelated packages or local `file://` paths.

```powershell
# From the repository root; create the venv only if it does not already exist.
Set-Location .\backend
if (-not (Test-Path .\.venv\Scripts\python.exe)) { python -m venv .venv }
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -c constraints-windows.txt
if ($LASTEXITCODE -ne 0) { throw 'Runtime dependency install failed' }
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt -c constraints-windows.txt
if ($LASTEXITCODE -ne 0) { throw 'Test dependency install failed' }
.\.venv\Scripts\python.exe -m pip check
Set-Location ..\frontend
npm.cmd ci
if ($LASTEXITCODE -ne 0) { throw 'Frontend dependency install failed' }
Set-Location ..
```

`npm.cmd ci` uses `frontend/package-lock.json` and replaces that directory's installed dependencies. Run it from `frontend/`, never the repository root. The empty historical root lockfile is excluded from Git. Existing developers can keep their working environment; fresh restores should not use `--system-site-packages`.

Configure FFmpeg in each PowerShell terminal that starts the backend or browser tests. If `ffmpeg` is already on PATH, use:

```powershell
$env:NOOR_FFMPEG = (Get-Command ffmpeg -ErrorAction Stop).Source
& $env:NOOR_FFMPEG -version
```

Otherwise use the full path to your installed executable, for example `$env:NOOR_FFMPEG = 'C:\Tools\ffmpeg\bin\ffmpeg.exe'`, then run the version check. That example path must exist on your computer. FFmpeg resolution is `NOOR_FFMPEG`, then PATH, then the optional machine-local `backend/.work/ffmpeg-path.txt`. The last file is ignored and must not be relied on after cloning.

## Normal development: two terminals

Open both terminals at the cloned repository root. In terminal 1, configure FFmpeg as above, then:

```powershell
Set-Location .\backend
$env:NOOR_MODE = 'mock'
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

In terminal 2:

```powershell
Set-Location .\frontend
npm.cmd run dev
```

Open the website at <http://127.0.0.1:5173>, Swagger at <http://127.0.0.1:8000/docs>, and health at <http://127.0.0.1:8000/api/health>. Development CORS permits localhost/127.0.0.1 on ports 5173 and 4173. Keep the terminals open; press **Ctrl+C in each terminal** to stop both servers.

## Validation

Stop manually started servers before browser tests so they exercise the expected entry point. Set FFmpeg in the test terminal first. From the repository root:

```powershell
Set-Location .\backend
$env:NOOR_MODE = 'mock'
$pytestTemp = '.work/pytest-' + [guid]::NewGuid().ToString('N')
New-Item -ItemType Directory -Path .work -Force | Out-Null
.\.venv\Scripts\python.exe -m pytest -q --basetemp=$pytestTemp
if ($LASTEXITCODE -ne 0) { throw 'Backend tests failed' }
Set-Location ..\frontend
npm.cmd run typecheck
if ($LASTEXITCODE -ne 0) { throw 'Typecheck failed' }
npm.cmd run lint
if ($LASTEXITCODE -ne 0) { throw 'Lint failed' }
npm.cmd run build
if ($LASTEXITCODE -ne 0) { throw 'Build failed' }
npm.cmd run test:e2e
if ($LASTEXITCODE -ne 0) { throw 'Development browser tests failed' }
npm.cmd run build:demo
if ($LASTEXITCODE -ne 0) { throw 'Demo build failed' }
npm.cmd run test:demo
if ($LASTEXITCODE -ne 0) { throw 'Demo browser tests failed' }
```

The unique pytest scratch path avoids clearing an older test directory. Browser suites start and stop their own servers, run sequentially with one worker and cover desktop, mobile and narrow viewports. No Playwright browser download is needed when Edge is installed. The normal suite reuses any backend already on 8000, so stopping existing servers matters. The demo suite also runs the shared regression specs. Current results and limitations are in [Git readiness](docs/GIT-READINESS.md); older validation files are historical evidence.

## Separate production-build demo: one origin

Stop the development backend and browser test servers first. From the root, with FFmpeg configured in this terminal:

```powershell
Set-Location .\frontend
npm.cmd run build:demo
if ($LASTEXITCODE -ne 0) { throw 'Demo build failed' }
Set-Location ..\backend
.\.venv\Scripts\python.exe -m app.demo
```

Open <http://127.0.0.1:8000>. No Vite server is used. Swagger/OpenAPI docs are intentionally disabled in this mode. Press **Ctrl+C once**, allowing up to 50 seconds for graceful shutdown. Rebuild after frontend changes and restart after backend changes. `dist-demo/` is generated separately from normal `dist/`; both stay out of Git.

This is a local mock preview, not a deployment or an authentication service. Keep its fixed loopback bind and single-process settings. The [demo runbook](backend/DEMO.md) explains its boundaries and historical validation; no tunnel or hosting setup is needed for local restoration.

## Configuration reference

No configuration file is required for the default mock workflows. [frontend/.env.example](frontend/.env.example) is safe to copy to `frontend/.env.local` if a custom API origin is needed. Vite loads that file in normal development/builds; restart/rebuild after changes. **Every `VITE_` value is public browser code: never put backend secrets there.**

[backend/.env.example](backend/.env.example) is a reference, not an automatically loaded file. The backend reads the process environment; set overrides with PowerShell, for example `$env:NOOR_INFERENCE_SECONDS = '15'`. It does not install or use dotenv. `Remove-Item Env:NOOR_INFERENCE_SECONDS -ErrorAction SilentlyContinue` restores the default for that terminal; a new terminal also avoids session-only overrides.

| Variable | Default and behavior |
| --- | --- |
| `VITE_API_BASE_URL` | `http://127.0.0.1:8000`; blank also uses this fallback. Give an origin without `/api`, because the client adds endpoint paths. Demo builds force same-origin relative URLs. |
| `NOOR_MODE` | `mock`. `model` makes unconfigured adapters unavailable (503); it does not load weights or enable real inference. Other values fail startup. |
| `NOOR_FFMPEG` | Optional explicit executable path; otherwise PATH, then `.work/ffmpeg-path.txt`. |
| `NOOR_VIDEO_BYTES` | `20971520` (20 MiB). |
| `NOOR_AUDIO_BYTES` | `10485760` (10 MiB). |
| `NOOR_IMAGE_BYTES` | `5242880` (5 MiB). |
| `NOOR_INFERENCE_SECONDS` | `15`, standalone inference budget. |
| `NOOR_SYNTHESIS_SECONDS` | `20`, synthesis budget. |
| `NOOR_ASSISTANT_SECONDS` | `45`, overall assistant workflow budget. |
| `PLAYWRIGHT_CHANNEL` | `msedge`; use `chrome` only if Chrome is installed. Test runner only. |
| `NOOR_REUSE_PREVIEW` | Unset: normal browser tests start their own preview. `1` allows reuse on 4173. |
| `NOOR_REUSE_DEMO` | Unset: demo tests start their own demo. `1` allows reuse on 8000. |

Numeric backend overrides must be positive integers. No environment switches exist for CORS, work directory, upload duration, capture intervals or concurrency. Code-level settings and protocol limits are described in the backend runbook. Defaults accept PCM16 WAV (8–48 kHz, mono/stereo, up to 10 seconds), single-frame JPEG/PNG (4096 pixels per side, 12 MP), and H.264 MP4 (5 seconds, 600 frames, 1920-pixel side limit, 2,073,600 pixels per frame).

Demo builds disable `.env` loading and public-directory copying. `NOOR_DEMO_PUBLIC_` is the Vite configuration's public prefix; the application currently consumes no variables with that prefix. `import.meta.env.MODE` is Vite's built-in mode and is set to `demo` by `build:demo`. The demo backend forces mocks and the default byte/inference limits plus a 30-second body upload deadline, 60 modifying requests per minute and one inference slot. It still resolves FFmpeg normally. Invalid `NOOR_` values can fail the imported development factory before demo startup: clear invalid overrides. The demo client fetch deadline is 85 seconds; live-capture requests retain their 50-second deadline. These are fixed code values, not environment settings.

## Models, privacy and repository boundaries

Real weights are stored separately. Model owners maintain their inference code and artifacts until integration is authorized. Integration is through `backend/app/adapters.py`; model versions, dependencies, licensing, labels, input/output contracts, evaluation, resource requirements and failure behavior must be verified before enabling real inference.

Khuzama's TTS handoff remains in the separate sibling directory `Noor-AI-TTS-Handoff` outside this checkout. Its ZIP/checkpoint is not required by the application and must not be copied into Git. It was not inspected, extracted or executed during repository preparation.

Commit source, tests, manifests, the frontend lockfile, Windows constraints, safe examples, documentation and `backend/assets/demo.mp4`. Ignore environments, dependencies, builds, browser traces/profiles, logs, caches, credentials, model weights and transient media. The original Word document, duplicate archive and loose note are kept locally and excluded by exact paths. Do not force-add them inadvertently. `.gitignore` cannot remove already tracked files or erase secrets from Git history; future accidental credential commits require revocation/rotation and history review.

There is no persistent media database. Audio/images are handled in memory; video decoding uses request-scoped files in ignored `backend/.work/`. Forced termination can leave temporary recordings. Browser failure traces may contain request/media data and stay ignored. Keep any necessary private backups outside the repository.

## Windows troubleshooting

| Problem | Resolution |
| --- | --- |
| `py` is not recognized | Use the tested `python` command. The Windows Python launcher is optional and absent on the validation computer. If `python` opens the Store, install/configure Python and reopen PowerShell, or invoke its full executable path with `&`. |
| Activation or `npm.ps1` is blocked | Use `.\.venv\Scripts\python.exe` directly and `npm.cmd`. No execution-policy change or environment activation is needed. |
| `No module named app` / missing `package.json` | Start Python from `backend/`; run npm from `frontend/`. Every terminal starts with its own working directory. |
| Existing venv uses global packages | Check `.venv/pyvenv.cfg`. Fresh setup must have `include-system-site-packages = false`. Preserve old environments separately; do not freeze an entire Anaconda installation into requirements. |
| Dependency install fails | Stop at the failed command; check registry access and the supported Python/Node versions. Use the lockfile/constraints. Do not remove dependencies from manifests or disable TLS verification to hide the failure. |
| FFmpeg missing or a valid MP4 returns 503 | Set `NOOR_FFMPEG` to an existing executable with H.264 decoding in the terminal starting the backend/tests. Demo startup requires it too. |
| Port 8000, 5173 or 4173 is occupied | Stop the project's other server with Ctrl+C. Do not run demo and development backend concurrently. `Get-NetTCPConnection -State Listen -LocalPort 8000,5173,4173 -ErrorAction SilentlyContinue` identifies listeners. |
| Browser tests cannot find Edge | Install Edge, or set `$env:PLAYWRIGHT_CHANNEL = 'chrome'` with Chrome installed. Tests use browser channels, not a globally installed Playwright CLI. |
| Camera/microphone unavailable | Open localhost/127.0.0.1, grant site permissions and check Windows device permissions. For incompatible MP4 recording, use the upload fallback. |
| UI points at an old API | Check `frontend/.env.local` and the terminal's `VITE_API_BASE_URL`, then restart Vite or rebuild. Development origins must match the allowed CORS ports. |
| Demo says missing/unexpected build | Run `npm.cmd run build:demo` from `frontend/`. Do not copy source, environment files or arbitrary assets into `dist-demo/`. |

The explicit commands are the setup procedure; no additional setup script or hidden service is necessary.
