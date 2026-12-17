<#
  Real-model verification: starts the two workers, then runs backend\tests\test_real_models.py with the real
  models in this console (the website must be stopped, so the GPU is not shared twice).
  Results: <app>\backend\.work\real_model_results.json  and  <app>\logs\real_tests.log
#>
$ErrorActionPreference = 'Stop'
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
& (Join-Path $Here 'STOP_NOOR.ps1') | Out-Null
$cfg = Get-Content (Join-Path $Here 'noor.local.json') -Raw -Encoding utf8 | ConvertFrom-Json
$Backend = Join-Path $cfg.app 'backend'; $Logs = Join-Path $cfg.app 'logs'
New-Item -ItemType Directory -Force -Path $Logs | Out-Null
# start the workers via START_NOOR's environment block, but not the website
$token = -join ((1..32) | ForEach-Object { '{0:x}' -f (Get-Random -Maximum 16) })
$env:NOOR_WORKER_TOKEN = $token; $env:NOOR_TTS_MODEL_DIR = $cfg.tts_model_dir; $env:NOOR_FFMPEG = $cfg.ffmpeg
$env:NOOR_TTS_DEVICE = $cfg.tts_device; $env:NOOR_SIGN_DEVICE = $cfg.sign_device; $env:NOOR_DEVICE = $cfg.main_device
$env:NOOR_SIGN_WORKER_URL = "http://127.0.0.1:$($cfg.sign_port)"; $env:NOOR_TTS_WORKER_URL = "http://127.0.0.1:$($cfg.tts_port)"
$env:NOOR_SIGN_WORKER_PORT = "$($cfg.sign_port)"; $env:NOOR_TTS_WORKER_PORT = "$($cfg.tts_port)"
$env:HF_HUB_OFFLINE = '1'; $env:TRANSFORMERS_OFFLINE = '1'; $env:YOLO_OFFLINE = '1'; $env:PYTHONIOENCODING = 'utf-8'; $env:PYTHONUTF8 = '1'
$env:NOOR_REAL_TESTS = '1'; $env:NOOR_MODE = 'model'
if ($cfg.ffmpeg) { $env:PATH = (Split-Path -Parent $cfg.ffmpeg) + ';' + $env:PATH }
$w = @()
$w += Start-Process $cfg.python_sign 'workers\sign_worker.py' -WorkingDirectory $Backend -WindowStyle Hidden -PassThru -RedirectStandardOutput "$Logs\sign_worker.out.log" -RedirectStandardError "$Logs\sign_worker.err.log"
$w += Start-Process $cfg.python_tts 'workers\tts_worker.py' -WorkingDirectory $Backend -WindowStyle Hidden -PassThru -RedirectStandardOutput "$Logs\tts_worker.out.log" -RedirectStandardError "$Logs\tts_worker.err.log"
Write-Host 'Workers started; running real-model checks (several minutes)...' -ForegroundColor Cyan
Push-Location $Backend
try {
  # Python's warnings go to a separate file, so PowerShell never treats them as errors; progress is shown live
  $out = "$Logs\real_tests.log"; $err = "$Logs\real_tests.err.log"
  $t = Start-Process $cfg.python_main '-u tests\test_real_models.py' -WorkingDirectory $Backend -NoNewWindow -PassThru `
        -RedirectStandardOutput $out -RedirectStandardError $err
  $null = $t.Handle   # needed so ExitCode is available later
  $shown = 0
  while ($true) {
    $done = $t.HasExited
    $lines = @(Get-Content -LiteralPath $out -Encoding utf8 -ErrorAction SilentlyContinue)
    if ($lines.Count -gt $shown) { $lines[$shown..($lines.Count - 1)] | ForEach-Object { Write-Host $_ }; $shown = $lines.Count }
    if ($done) { break }
    Start-Sleep 2
  }
  $t.WaitForExit(); $code = $t.ExitCode
} finally {
  Pop-Location
  # worker memory (process tree working set) for the report
  $names = @('sign_worker', 'tts_worker'); $i = 0
  $mem = foreach ($p in $w) {
    $ids = @($p.Id) + @(Get-CimInstance Win32_Process -Filter "ParentProcessId=$($p.Id)" | ForEach-Object { $_.ProcessId })
    $ws = (Get-Process -Id $ids -ErrorAction SilentlyContinue | Measure-Object WorkingSet64 -Sum).Sum
    "{0}  {1:N0} MB" -f $names[$i++], ($ws / 1MB)
  }
  $mem | Out-File -Encoding utf8 "$Logs\worker_memory.txt"
  foreach ($p in $w) { taskkill.exe /PID $p.Id /T /F | Out-Null }
}
# GPU memory snapshot for the report
try { nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv | Out-File -Encoding utf8 "$Logs\gpu_after_tests.txt" } catch { }
if ($code -eq 0) { Write-Host "`nALL REAL-MODEL CHECKS PASSED" -ForegroundColor Green } else { Write-Host "`nSome checks failed - see $Logs\real_tests.log" -ForegroundColor Red }
