<# Stops only Noor's own processes: the ones START_NOOR / START_NOOR_ONLINE recorded, plus any Noor
   process (python from Noor's environments, or this folder's cloudflared) still listening on Noor's ports. #>
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$PidFile = Join-Path $Here '.noor-processes.json'
$ids = New-Object System.Collections.Generic.List[int]
function Add-Pids($node) { foreach ($x in @($node)) { if ($null -eq $x) { continue }
    if ($x -is [System.Array]) { Add-Pids $x } elseif ($x.pid) { foreach ($i in @($x.pid)) { $ids.Add([int]$i) } } } }
if (Test-Path $PidFile) { Add-Pids (Get-Content $PidFile -Raw -Encoding utf8 | ConvertFrom-Json) }
$cfgFile = Join-Path $Here 'noor.local.json'
if (Test-Path $cfgFile) {
  $cfg = Get-Content $cfgFile -Raw -Encoding utf8 | ConvertFrom-Json
  $ours = @($cfg.python_main, $cfg.python_sign, $cfg.python_tts) | Where-Object { $_ } | ForEach-Object { Split-Path -Parent (Split-Path -Parent $_) }
  foreach ($port in $cfg.port, $cfg.sign_port, $cfg.tts_port, 20241) {
    foreach ($c in @(Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue)) {
      $w = Get-CimInstance Win32_Process -Filter "ProcessId=$($c.OwningProcess)" -ErrorAction SilentlyContinue
      $exe = "$($w.ExecutablePath) $($w.CommandLine)"
      $mine = ($w.Name -eq 'cloudflared.exe' -and $exe -like "*$Here*") -or ($ours | Where-Object { $exe -like "*$_*" }) -or
              ($w.Name -like 'python*' -and $w.CommandLine -match 'app\.server|sign_worker|tts_worker')
      if ($mine) { $ids.Add([int]$c.OwningProcess) }
    }
  }
}
$stopped = 0
foreach ($id in ($ids | Select-Object -Unique)) {
  $proc = Get-Process -Id $id -ErrorAction SilentlyContinue
  if ($proc -and ($proc.ProcessName -like 'python*' -or $proc.ProcessName -eq 'cloudflared')) {
    taskkill.exe /PID $id /T /F | Out-Null      # venv python.exe has a child process: stop the tree
    Write-Host "stopped $($proc.ProcessName) (pid $id)"; $stopped++
  }
}
if (Test-Path $PidFile) { Remove-Item $PidFile }
if ($stopped) { Write-Host 'Noor AI stopped.' -ForegroundColor Green } else { Write-Host 'Noor is not running (nothing to stop).' }
