# Restore Noor AI on Windows

The application uses deterministic mocks. No trained models, API keys or TTS handoff package are needed. See the [README](../README.md) for configuration, architecture and troubleshooting, and [Git readiness](GIT-READINESS.md) for the exact validation record.

## 1. Install prerequisites and clone

Use Python **3.14.6**, Node **22.18.0** with npm **10.9.3**, Git for Windows, Microsoft Edge and a separate FFmpeg executable with H.264 decoding. Other supported Node versions are listed in the README. Open PowerShell in the parent directory where you want the project. Once the private repository has been created, replace `YOUR-ACCOUNT`:

```powershell
python --version
node --version
npm.cmd --version
git --version
git clone https://github.com/YOUR-ACCOUNT/Noor-AI-SIC.git
Set-Location .\Noor-AI-SIC
```

Use your own GitHub login for the private clone. If you already have a checkout, open PowerShell at its root and skip cloning.

## 2. Install project dependencies

Start at the repository root:

```powershell
Set-Location .\backend
if (-not (Test-Path .\.venv\Scripts\python.exe)) { python -m venv .venv }
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -c constraints-windows.txt
if ($LASTEXITCODE -ne 0) { throw 'Runtime install failed' }
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt -c constraints-windows.txt
if ($LASTEXITCODE -ne 0) { throw 'Test dependency install failed' }
.\.venv\Scripts\python.exe -m pip check
Set-Location ..\frontend
npm.cmd ci
if ($LASTEXITCODE -ne 0) { throw 'Frontend install failed' }
Set-Location ..
```

This leaves you at the root. No activation script or global pip installation is needed. Keep `frontend/package-lock.json` and `backend/constraints-windows.txt`; they record dependency versions. Do not copy another computer's virtual environment. A fresh venv should have `include-system-site-packages = false` in `backend/.venv/pyvenv.cfg`.

## 3. Configure FFmpeg

Run this in **each terminal that will start the backend or tests**, if FFmpeg is on PATH:

```powershell
$env:NOOR_FFMPEG = (Get-Command ffmpeg -ErrorAction Stop).Source
& $env:NOOR_FFMPEG -version
```

If it is not on PATH, replace the example below with your actual executable path:

```powershell
$env:NOOR_FFMPEG = 'C:\Tools\ffmpeg\bin\ffmpeg.exe'
if (-not (Test-Path -LiteralPath $env:NOOR_FFMPEG)) { throw 'Set your actual FFmpeg path' }
& $env:NOOR_FFMPEG -version
```

The old machine's `.work/ffmpeg-path.txt` is not included in Git. No `.env` file is necessary. Backend `.env.example` is documentation only; use `$env:NAME` for optional settings. Frontend defaults to the local backend on port 8000.

## 4. Start normal development

Open **terminal 1 at the repository root**, configure FFmpeg as above, then run:

```powershell
Set-Location .\backend
$env:NOOR_MODE = 'mock'
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Open **terminal 2 at the repository root**:

```powershell
Set-Location .\frontend
npm.cmd run dev
```

- Website: <http://127.0.0.1:5173>
- Swagger/API docs: <http://127.0.0.1:8000/docs>
- Health: <http://127.0.0.1:8000/api/health>

Keep both terminals open while using the app. **Stop both servers with Ctrl+C in each terminal.**

## 5. Run checks and build

Stop the servers from step 4. Open a terminal at the repository root, configure FFmpeg from step 3, then:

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
Set-Location ..
```

Tests start their own servers and use installed Edge. Normal browser tests use ports 8000 and 4173; demo browser tests use port 8000. Run the suites sequentially. For installed Chrome instead, set `$env:PLAYWRIGHT_CHANNEL = 'chrome'` before tests. Do not reuse unrelated servers.

## 6. Start the separate production-build demo

Stop any development/test servers. At the repository root, configure FFmpeg from step 3, then:

```powershell
Set-Location .\frontend
npm.cmd run build:demo
if ($LASTEXITCODE -ne 0) { throw 'Demo build failed' }
Set-Location ..\backend
.\.venv\Scripts\python.exe -m app.demo
```

Open <http://127.0.0.1:8000>. This serves the compiled app and API together. It forces mock adapters; Swagger is disabled. Vite and port 5173 are not used. Stop with **Ctrl+C once** and allow up to 50 seconds for shutdown. Rebuild after frontend edits. See the [demo runbook](../backend/DEMO.md) for limits.

If PowerShell blocks scripts, keep using `npm.cmd` and the venv's `python.exe` directly. If `py` is missing, use `python`; the launcher is optional. For a missing module or manifest, recheck the working directory. Do not continue past a failed installation or test command.
