<#
  Noor AI - one-time setup on this PC (no administrator rights, nothing installed globally).
    1. Extracts Noor-AI-SIC-Final-Integrated.zip next to this script (if not done yet)
    2. Finds the three Python environments that were already verified on this laptop
    3. Finds FFmpeg
    4. Collects the large model files into Noor-AI-Model-Assets (copies; originals are not touched),
       checks their SHA-256 and links the vision file into the app
    5. Writes noor.local.json, which START_NOOR.ps1 reads
  Nothing is downloaded. Re-running is safe.
#>
$ErrorActionPreference = 'Stop'
$Here      = Split-Path -Parent $MyInvocation.MyCommand.Path
$AppName   = 'Noor-AI-SIC-Final-Integrated'
$App       = Join-Path $Here $AppName
$Assets    = Join-Path $Here 'Noor-AI-Model-Assets'
$Delivery  = Join-Path (Split-Path -Parent $Here) 'Noor-AI-Final-Delivery'
# Server copy: reuse the model files and the ZIP already in Noor-AI-Final-Delivery (no 2.3 GB duplicate)
if (-not (Test-Path "$Assets\tts\model\model.pth") -and (Test-Path "$Delivery\Noor-AI-Model-Assets\tts\model\model.pth")) { $Assets = "$Delivery\Noor-AI-Model-Assets" }
if (-not (Test-Path (Join-Path $Here 'Noor-AI-SIC-Final-Integrated.zip')) -and (Test-Path "$Delivery\Noor-AI-SIC-Final-Integrated.zip")) {
    Copy-Item -LiteralPath "$Delivery\Noor-AI-SIC-Final-Integrated.zip" -Destination $Here
    Copy-Item -LiteralPath "$Delivery\Noor-AI-SIC-Final-Integrated.zip.sha256" -Destination $Here -ErrorAction SilentlyContinue
}
$Downloads = Split-Path -Parent $Here
$Proj      = Join-Path $Downloads 'drive-download-20261208T081632Z-1-001'
function Say($t, $c = 'Gray') { Write-Host $t -ForegroundColor $c }
function Ok($t)   { Say "  [OK]   $t" Green }
function Warn($t) { Say "  [WARN] $t" Yellow }
function Bad($t)  { Say "  [FAIL] $t" Red; $script:failed = $true }
$failed = $false

Say "`n=== Noor AI setup ===" Cyan
# ---------------------------------------------------------------- 1. app folder
$shaFile = Join-Path $Here 'Noor-AI-SIC-Final-Integrated.zip.sha256'
$want = if (Test-Path $shaFile) { ((Get-Content $shaFile | Select-Object -First 1) -split ' ')[0] } else { '' }
$stamp = Join-Path $App '.package-sha256'
$current = if (Test-Path $stamp) { (Get-Content $stamp -Raw).Trim() } else { '' }
$havePkg = (Test-Path "$App.zip") -or (Get-ChildItem -LiteralPath $Here -Filter "$AppName.zip.part*")
if (-not (Test-Path (Join-Path $App 'backend\app\main.py')) -or ($havePkg -and $want -and $current -ne $want)) {
    $zip = "$App.zip"
    $parts = Get-ChildItem -LiteralPath $Here -Filter "$AppName.zip.part*" | Sort-Object Name
    if ($parts) {
        if (Test-Path $zip) { Remove-Item -LiteralPath $zip }     # replaced by the newer package
        Say "Joining $($parts.Count) parts into $AppName.zip ..."
        $out = [IO.File]::Create($zip)
        try { foreach ($p in $parts) { $in = [IO.File]::OpenRead($p.FullName); $in.CopyTo($out); $in.Close() } } finally { $out.Close() }
    }
    if (-not (Test-Path $zip)) { throw "Missing $zip" }
    if ($want -and ((Get-FileHash -Algorithm SHA256 -LiteralPath $zip).Hash.ToLower() -ne $want)) { Remove-Item $zip; throw "ZIP checksum mismatch - copy the parts again." }
    if ($parts) { $parts | Remove-Item }
    Say "Extracting $AppName.zip ..."
    Expand-Archive -LiteralPath $zip -DestinationPath $Here -Force
    if ($want) { Set-Content -LiteralPath $stamp -Value $want -Encoding ascii }
}
if (Test-Path (Join-Path $App 'frontend\dist-demo\index.html')) { Ok "App folder: $App" } else { Bad "App folder incomplete: $App" }

# ---------------------------------------------------------------- 2. environments
function FirstPath([string[]]$c) { foreach ($p in $c) { if ($p -and (Test-Path -LiteralPath $p)) { return (Resolve-Path -LiteralPath $p).Path } }; return $null }
$py = [ordered]@{
  main = FirstPath @($env:NOOR_PY_MAIN, "$Proj\_claude_test\venv_main\Scripts\python.exe")
  sign = FirstPath @($env:NOOR_PY_SIGN, "$Downloads\Noor_SignRecognition_Test\venv_sign_rec\Scripts\python.exe")
  tts  = FirstPath @($env:NOOR_PY_TTS,  "$Proj\_claude_test\venv_tts\Scripts\python.exe")
}
$checks = @{
  main = 'import fastapi, uvicorn, multipart, torch, ultralytics, faster_whisper, sentence_transformers, sklearn, easyocr, PIL; print(torch.__version__, torch.cuda.is_available())'
  sign = 'import torch, mediapipe, cv2; print(torch.__version__, torch.cuda.is_available())'
  tts  = 'import TTS, torch; print(torch.__version__, torch.cuda.is_available())'
}
foreach ($k in @($py.Keys)) {
  if (-not $py[$k]) { Bad "Python environment '$k' not found. Set `$env:NOOR_PY_$($k.ToUpper()) to its python.exe (see DEPLOYMENT.md, section 'New PC')."; continue }
  $out = & $py[$k] -c $checks[$k] 2>&1
  if ($LASTEXITCODE -eq 0) { Ok "env $k  ($($py[$k]))  torch/cuda: $out" } else { Bad "env $k cannot import its packages:`n$out" }
}

# ---------------------------------------------------------------- 3. FFmpeg
$ff = $env:NOOR_FFMPEG
if (-not $ff) { $c = Get-Command ffmpeg.exe -ErrorAction SilentlyContinue; if ($c) { $ff = $c.Source } }
if (-not $ff) {
  $root = Join-Path $env:LOCALAPPDATA 'Microsoft\WinGet\Packages'
  if (Test-Path $root) { $hit = Get-ChildItem $root -Recurse -Filter ffmpeg.exe -File -ErrorAction SilentlyContinue | Where-Object { $_.DirectoryName -like '*shared*' -or $_.DirectoryName -like '*bin*' } | Select-Object -First 1; if ($hit) { $ff = $hit.FullName } }
}
if ($ff -and (Test-Path $ff)) { Ok "FFmpeg: $ff" } else { Bad 'FFmpeg not found (winget install Gyan.FFmpeg.Shared, then run setup again).' }

# ---------------------------------------------------------------- 4. model assets
New-Item -ItemType Directory -Force -Path "$Assets\vision", "$Assets\tts\model" | Out-Null
function Sha($f) { (Get-FileHash -Algorithm SHA256 -LiteralPath $f).Hash.ToLower() }
function Gather($name, $dest, [string[]]$candidates, $prefix) {
  if (-not (Test-Path -LiteralPath $dest)) {
    $src = FirstPath $candidates
    if (-not $src -and (Test-Path $Proj)) {
      $src = (Get-ChildItem -LiteralPath $Proj -Recurse -Filter $name -File -ErrorAction SilentlyContinue |
              Where-Object { $_.FullName -notlike '*\venv*' } | Select-Object -First 1).FullName
    }
    if (-not $src) { Bad "$name not found. Put it at $dest"; return }
    Say "  copying $name from $src ..."
    Copy-Item -LiteralPath $src -Destination $dest
  }
  $h = Sha $dest
  if ($prefix -and -not $h.StartsWith($prefix)) { Bad "$name checksum $h does not match the verified file ($prefix...)"; return }
  Ok "$name  sha256 $h"
}
Gather 'mobileclip2_b.ts' "$Assets\vision\mobileclip2_b.ts" @("$Proj\mobileclip2_b.ts", "$Proj\models\mobileclip2_b.ts") '35d7f213'
$xttsDir = "$Proj\handoff_package\model"
Gather 'model.pth'   "$Assets\tts\model\model.pth"   @("$xttsDir\model.pth") '35ab19db'
foreach ($f in 'config.json', 'vocab.json') {
  $d = "$Assets\tts\model\$f"
  if (-not (Test-Path $d)) { Copy-Item -LiteralPath (Join-Path $App "backend\components\tts\model\$f") -Destination $d }
}
# vision loads the file from its own models folder: hard link (no extra disk space), copy if linking fails
$vis = Join-Path $App 'backend\components\vision\models\mobileclip2_b.ts'
if ((Test-Path "$Assets\vision\mobileclip2_b.ts") -and -not (Test-Path $vis)) {
  try { New-Item -ItemType HardLink -Path $vis -Target "$Assets\vision\mobileclip2_b.ts" | Out-Null }
  catch { Copy-Item -LiteralPath "$Assets\vision\mobileclip2_b.ts" -Destination $vis }
}
if (Test-Path $vis) { Ok 'vision model file in place' }
# checksum list for the hand-over folder
if ($Assets.StartsWith($Here)) { Get-ChildItem -LiteralPath $Assets -Recurse -File | Where-Object { $_.Name -notin 'SHA256SUMS.txt', 'README.md' } |
  ForEach-Object { "{0}  {1}" -f (Sha $_.FullName), $_.FullName.Substring($Assets.Length + 1).Replace('\', '/') } |
  Set-Content -Encoding ascii "$Assets\SHA256SUMS.txt" }

# ---------------------------------------------------------------- 5. Hugging Face cache (offline)
$hub = Join-Path $env:USERPROFILE '.cache\huggingface\hub'
$wanted = @('models--mobiuslabsgmbh--faster-whisper-large-v3-turbo', 'models--Systran--faster-whisper-small', 'models--intfloat--multilingual-e5-base')
foreach ($m in $wanted) { if (Test-Path (Join-Path $hub $m)) { Ok "HF cache: $m" } else { Warn "HF cache missing $m (speech may need a one-time download)" } }

# ---------------------------------------------------------------- 5b. cloudflared (online link)
$Tools = Join-Path $Here 'tools'; $cf = Join-Path $Tools 'cloudflared.exe'
$cfParts = Get-ChildItem -LiteralPath $Tools -Filter 'cloudflared.exe.part*' -ErrorAction SilentlyContinue | Sort-Object Name
if ($cfParts) {
  if (Test-Path $cf) { Remove-Item -LiteralPath $cf }
  $out = [IO.File]::Create($cf)
  try { foreach ($p in $cfParts) { $in = [IO.File]::OpenRead($p.FullName); $in.CopyTo($out); $in.Close() } } finally { $out.Close() }
  $cfParts | Remove-Item
}
$cfSha = 'd0e5ea55d46d0d28e5b55029f5a960b08751594634eb75e43652aeeb0082bcba'   # cloudflared 2026.12.0, official GitHub release
if (Test-Path $cf) {
  if ((Sha $cf) -eq $cfSha) { Ok 'cloudflared 2026.12.0 ready (for the online link)' } else { Remove-Item -LiteralPath $cf; Bad 'cloudflared.exe checksum mismatch - file removed' }
} else { Warn 'tools\cloudflared.exe missing: START_NOOR_ONLINE will not work (START_NOOR still works)' }

# ---------------------------------------------------------------- 6. write config
$cfg = [ordered]@{
  app = $App; python_main = $py.main; python_sign = $py.sign; python_tts = $py.tts; ffmpeg = $ff
  tts_model_dir = "$Assets\tts\model"; port = 8000; sign_port = 8101; tts_port = 8102
  tts_device = 'auto'; sign_device = 'cpu'; main_device = 'auto'
}
$cfg | ConvertTo-Json | Set-Content -Encoding utf8 (Join-Path $Here 'noor.local.json')
Ok "Settings saved to noor.local.json (edit devices there if the GPU runs out of memory)"

if ($py.main) {
  Push-Location (Join-Path $App 'backend')
  $o = & $py.main -c "import app.server, app.integrations; print('backend imports OK')" 2>&1
  Pop-Location
  if ($LASTEXITCODE -eq 0) { Ok $o } else { Bad "backend import failed:`n$o" }
}
if ($failed) { Say "`nSetup finished WITH PROBLEMS - see [FAIL] lines above." Red; exit 1 }
Say "`nSetup complete. Next: double-click START_NOOR.bat" Green
