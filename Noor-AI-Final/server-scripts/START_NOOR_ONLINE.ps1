<#
  Noor AI online: runs everything on THIS laptop (models use its GPU) and opens a temporary public
  https link through Cloudflare (free "quick tunnel", no account), or localhost.run (slow) if Cloudflare fails. Anyone with the link can use the site,
  so share it only with the team and the evaluators.
    - The link changes every time you start. It is shown here and saved to NOOR_LINK.txt.
    - Keep this window open (you can minimise it): it keeps the laptop awake while Noor is online.
    - To stop: close this window, then double-click STOP_NOOR.bat.
#>
$ErrorActionPreference = 'Stop'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12   # Windows PowerShell 5.1 default is too old for HTTPS checks
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$cf = Join-Path $Here 'tools\cloudflared.exe'
if (-not (Test-Path $cf)) { throw 'tools\cloudflared.exe is missing - run SETUP_NOOR.bat first.' }

# the site must accept the tunnel's host name (*.trycloudflare.com); same-origin checks stay on
$env:NOOR_ALLOWED_HOSTS = '127.0.0.1,localhost,*.trycloudflare.com,*.lhr.life'
$env:NOOR_PUBLIC_ORIGINS = 'https://*.lhr.life'   # localhost.run links (fallback); Cloudflare links are handled by the site itself
& (Join-Path $Here 'START_NOOR.ps1') -NoBrowser
if (-not (Test-Path (Join-Path $Here '.noor-processes.json'))) { Write-Host 'Noor did not start - nothing to put online.' -ForegroundColor Red; exit 1 }

$cfg = Get-Content (Join-Path $Here 'noor.local.json') -Raw -Encoding utf8 | ConvertFrom-Json
try { Invoke-RestMethod "http://127.0.0.1:$($cfg.port)/api/health" -TimeoutSec 10 | Out-Null }
catch { Write-Host 'The Noor website is not answering - run STOP_NOOR.bat and try again.' -ForegroundColor Red; exit 1 }
$Logs = Join-Path $cfg.app 'logs'
$pidFile = Join-Path $Here '.noor-processes.json'
# A tunnel link is only usable once its DNS name is published. Check that through Google's public DNS
# (so this laptop's DNS does not cache a 'not found'), then open the site through the link.
function Test-Link($u) {
  $name = ([Uri]$u).Host; $t0 = Get-Date
  Write-Host "  got $u - checking that it works from the internet..."
  while (((Get-Date) - $t0).TotalSeconds -lt 150) {
    try {
      $d = Invoke-RestMethod "https://dns.google/resolve?name=$name&type=A" -TimeoutSec 10   # public DNS (JSON), not this laptop's cache
      if ($d.Status -eq 0 -and $d.Answer) {
        try { $r = Invoke-WebRequest "$u/api/health" -UseBasicParsing -TimeoutSec 20; if ($r.StatusCode -eq 200) { return $true } } catch { }
      }
    } catch { }
    Start-Sleep 5
  }
  return $false
}
function Open-Tunnel($label, $exe, $exeArgs, $pattern) {
  $out = Join-Path $Logs "tunnel_$label.out.log"; $err = Join-Path $Logs "tunnel_$label.err.log"
  foreach ($f in $out, $err) { Remove-Item -LiteralPath $f -ErrorAction SilentlyContinue }
  $p = Start-Process -FilePath $exe -ArgumentList $exeArgs -WindowStyle Hidden -PassThru -RedirectStandardOutput $out -RedirectStandardError $err
  $null = $p.Handle
  # register the tunnel so STOP_NOOR stops it too
  $procs = New-Object System.Collections.ArrayList
  $saved = Get-Content $pidFile -Raw -Encoding utf8 | ConvertFrom-Json
  foreach ($x in $saved) { [void]$procs.Add(@{ name = $x.name; pid = $x.pid }) }   # foreach unrolls the JSON array
  [void]$procs.Add(@{ name = "tunnel_$label"; pid = $p.Id })
  ConvertTo-Json -InputObject $procs.ToArray() | Set-Content -Encoding utf8 $pidFile
  Write-Host "  $label (can take up to 3 minutes on a slow connection)..."
  $t0 = Get-Date
  while (((Get-Date) - $t0).TotalSeconds -lt 120) {
    Start-Sleep 3
    foreach ($f in $out, $err) {
      $m = Select-String -LiteralPath $f -Pattern $pattern -ErrorAction SilentlyContinue | Where-Object { $_.Line -notmatch 'api\.trycloudflare' } | Select-Object -First 1
      if ($m) {
        $u = $m.Matches[0].Value; if ($u -notlike 'https://*') { $u = "https://$u" }
        if (Test-Link $u) { return @{ url = $u; proc = $p } }
        Write-Host '  this link does not work from the internet - trying another way.' -ForegroundColor Yellow
        taskkill.exe /PID $p.Id /T /F | Out-Null; return $null
      }
    }
    if ($p.HasExited) { Write-Host "  stopped (code $($p.ExitCode))." -ForegroundColor Yellow; return $null }
  }
  taskkill.exe /PID $p.Id /T /F | Out-Null
  return $null
}
$cfPattern = 'https://[a-z0-9-]+\.trycloudflare\.com'
# 1) Cloudflare quick tunnel (fast, no account)  2) localhost.run through Windows' own SSH client (slow fallback)
$r = Open-Tunnel 'cloudflare' $cf @('tunnel', '--no-autoupdate', '--url', "http://127.0.0.1:$($cfg.port)") $cfPattern
$ssh = Join-Path $env:WINDIR 'System32\OpenSSH\ssh.exe'
if (-not $r -and (Test-Path $ssh)) {
  Write-Host '  Cloudflare failed - trying localhost.run (free, but slow: photos and voice may time out).' -ForegroundColor Yellow
  $r = Open-Tunnel 'localhost_run' $ssh @('-o', 'StrictHostKeyChecking=accept-new', '-o', 'ServerAliveInterval=30', '-o', 'ExitOnForwardFailure=yes',
                                         '-o', 'BatchMode=yes', '-T', '-R', "80:127.0.0.1:$($cfg.port)", 'nokey@localhost.run', '--', '--output', 'json') '(?<![a-z0-9.-])(?:[a-z0-9-]+\.)+lhr\.life'
}
if (-not $r) {
  Write-Host "Could not open an online link. Noor still works on this laptop: http://127.0.0.1:$($cfg.port)" -ForegroundColor Red
  Write-Host "Details: $Logs\tunnel_*.log" -ForegroundColor Red
  exit 1
}
$url = $r.url; $p = $r.proc
Set-Content -Encoding utf8 (Join-Path $Here 'NOOR_LINK.txt') $url
Write-Host ''
Write-Host '=====================================================================' -ForegroundColor Green
Write-Host "  NOOR AI IS ONLINE:  $url" -ForegroundColor Green
Write-Host '  Send this link to Nour (also saved in NOOR_LINK.txt).' -ForegroundColor Green
Write-Host '  Checked: the link opens the site from the internet.' -ForegroundColor Green
Write-Host '=====================================================================' -ForegroundColor Green
Start-Process $url

# keep the laptop awake while this window is open (released automatically when it closes)
Add-Type -Namespace Noor -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[Noor.Power]::SetThreadExecutionState([uint32]2147483649) | Out-Null   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
Write-Host "`nKeep this window open (minimise it). Do not close the laptop lid. Status every minute:"
while ($true) {
  Start-Sleep 60
  $up = -not $p.HasExited
  try { $h = (Invoke-RestMethod "http://127.0.0.1:$($cfg.port)/api/health" -TimeoutSec 10).data; $ok = $h.models_ready } catch { $ok = $false }
  Write-Host ("  {0:HH:mm}  link: {1}   models ready: {2}" -f (Get-Date), $(if ($up) { 'online' } else { 'STOPPED' }), $ok)
  if (-not $up) { Write-Host 'The online link stopped. Run STOP_NOOR.bat, then START_NOOR_ONLINE.bat again (new link).' -ForegroundColor Red; break }
}
