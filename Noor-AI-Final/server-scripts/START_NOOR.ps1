<#
  Noor AI - start the full system with the real models (run SETUP_NOOR first).
    sign worker  (Mohammed Ali's recogniser)  -> its own environment, port 8101
    TTS worker   (Khuzama's Arabic XTTS)      -> its own environment, port 8102
    Noor server  (website + API + vision, camera guide, speech, intent, retrieval) -> http://127.0.0.1:8000
  All three listen on 127.0.0.1 only. Logs: <app>\logs. Stop with STOP_NOOR.bat.
  Options:  -NoBrowser   -Mock (website with fixed demo answers, no models)
#>
param([switch]$NoBrowser, [switch]$Mock)
$ErrorActionPreference = 'Stop'
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$cfgFile = Join-Path $Here 'noor.local.json'
if (-not (Test-Path $cfgFile)) { throw 'Run SETUP_NOOR.bat first.' }
$cfg = Get-Content $cfgFile -Raw -Encoding utf8 | ConvertFrom-Json
$Backend = Join-Path $cfg.app 'backend'
$Logs = Join-Path $cfg.app 'logs'
$PidFile = Join-Path $Here '.noor-processes.json'
New-Item -ItemType Directory -Force -Path $Logs | Out-Null
if (Test-Path $PidFile) { Write-Host 'Noor already seems to be running. Run STOP_NOOR.bat first.' -ForegroundColor Yellow; exit 1 }

function PortBusy($p) { [bool](Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue) }
foreach ($p in $cfg.port, $cfg.sign_port, $cfg.tts_port) { if (PortBusy $p) { throw "Port $p is already in use. Close the program using it (or STOP_NOOR.bat) and try again." } }

# ---- environment for the child processes (inherited; nothing is saved system-wide)
$token = -join ((1..32) | ForEach-Object { '{0:x}' -f (Get-Random -Maximum 16) })
$envs = @{
  NOOR_MODE = $(if ($Mock) { 'mock' } else { 'model' }); NOOR_PORT = "$($cfg.port)"; NOOR_HOST = '127.0.0.1'
  NOOR_SIGN_WORKER_URL = "http://127.0.0.1:$($cfg.sign_port)"; NOOR_TTS_WORKER_URL = "http://127.0.0.1:$($cfg.tts_port)"
  NOOR_SIGN_WORKER_PORT = "$($cfg.sign_port)"; NOOR_TTS_WORKER_PORT = "$($cfg.tts_port)"
  NOOR_WORKER_TOKEN = $token; NOOR_TTS_MODEL_DIR = $cfg.tts_model_dir; NOOR_FFMPEG = $cfg.ffmpeg
  NOOR_DEVICE = $cfg.main_device; NOOR_TTS_DEVICE = $cfg.tts_device; NOOR_SIGN_DEVICE = $cfg.sign_device
  NOOR_INFERENCE_SECONDS = '60'; NOOR_ASSISTANT_SECONDS = '80'; NOOR_SYNTHESIS_SECONDS = '80'; NOOR_SIGN_SECONDS = '60'
  HF_HUB_OFFLINE = '1'; TRANSFORMERS_OFFLINE = '1'; HF_HUB_DISABLE_TELEMETRY = '1'; YOLO_OFFLINE = '1'
  PYTHONIOENCODING = 'utf-8'; PYTHONUTF8 = '1'
}
foreach ($k in $envs.Keys) { Set-Item -Path "Env:$k" -Value $envs[$k] }
if ($cfg.ffmpeg) { $env:PATH = (Split-Path -Parent $cfg.ffmpeg) + ';' + $env:PATH }

function Launch($name, $python, $arguments) {
  $p = Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $Backend -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $Logs "$name.out.log") -RedirectStandardError (Join-Path $Logs "$name.err.log")
  Write-Host ("  started {0,-12} pid {1}" -f $name, $p.Id)
  return @{ name = $name; pid = $p.Id }
}
Write-Host "`n=== Starting Noor AI ($($envs.NOOR_MODE) mode) ===" -ForegroundColor Cyan
$procs = @()
if (-not $Mock) {
  $procs += Launch 'sign_worker' $cfg.python_sign 'workers\sign_worker.py'
  $procs += Launch 'tts_worker'  $cfg.python_tts  'workers\tts_worker.py'
}
$procs += Launch 'noor_server' $cfg.python_main '-m app.server'
$procs | ConvertTo-Json | Set-Content -Encoding utf8 $PidFile

# ---- wait for the website, then for the models
$base = "http://127.0.0.1:$($cfg.port)"
$t0 = Get-Date
while ($true) {
  try { Invoke-RestMethod "$base/api/health" -TimeoutSec 5 | Out-Null; break } catch { }
  if (((Get-Date) - $t0).TotalSeconds -gt 120) { Write-Host "Server did not start. See $Logs\noor_server.err.log" -ForegroundColor Red; exit 1 }
  if (-not (Get-Process -Id $procs[-1].pid -ErrorAction SilentlyContinue)) { Write-Host "Server stopped. See $Logs\noor_server.err.log" -ForegroundColor Red; exit 1 }
  Start-Sleep 2
}
Write-Host "  website is up: $base" -ForegroundColor Green
if (-not $NoBrowser) { Start-Process $base }
if ($Mock) { exit 0 }
Write-Host '  loading models (first start can take a few minutes)...'
$last = ''
while (((Get-Date) - $t0).TotalSeconds -lt 900) {
  try { $h = (Invoke-RestMethod "$base/api/health" -TimeoutSec 10).data } catch { Start-Sleep 3; continue }
  $line = ($h.components | ForEach-Object { "$($_.module)=$($_.status)" }) -join '  '
  if ($line -ne $last) { Write-Host "  $line"; $last = $line }
  if (-not ($h.components | Where-Object { $_.status -eq 'loading' })) { break }
  Start-Sleep 3
}
$bad = $h.components | Where-Object { $_.status -ne 'ready' }
if ($bad) {
  Write-Host "`nNot ready: $(($bad | ForEach-Object { "$($_.module) ($($_.detail))" }) -join ', ')" -ForegroundColor Yellow
  Write-Host "The rest of Noor works. Details: $Logs" -ForegroundColor Yellow
} else { Write-Host "`nAll models ready. Noor AI is running at $base" -ForegroundColor Green }
Write-Host 'Keep this PC awake. To stop: double-click STOP_NOOR.bat'
