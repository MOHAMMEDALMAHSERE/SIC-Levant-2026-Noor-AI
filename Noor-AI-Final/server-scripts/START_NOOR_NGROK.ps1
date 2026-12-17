<#
  Noor AI online through ngrok: runs everything on THIS laptop and shares it at your fixed ngrok link
  (https://<your-domain>.ngrok-free.app). Anyone with the link can use the site, so share it only with the team.
  One-time setup (you do this yourself, never share the token):
    1. Free account at ngrok.com.  2. In PowerShell: winget install ngrok.ngrok
    3. ngrok config add-authtoken <your token from the ngrok dashboard>
    4. Note your free static domain (ngrok dashboard -> Domains).
  Then double-click START_NOOR_NGROK.bat. Keep the window open; to stop: close it, then run STOP_NOOR.bat.
#>
$ErrorActionPreference = 'Stop'
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path

$ngrok = (Get-Command ngrok -ErrorAction SilentlyContinue).Source
if (-not $ngrok) {
  $cand = Get-ChildItem (Join-Path $env:LOCALAPPDATA 'Microsoft\WinGet\Packages') -Filter ngrok.exe -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
  if ($cand) { $ngrok = $cand.FullName }
}
if (-not $ngrok) {
  Write-Host 'ngrok is not installed. In PowerShell run:  winget install ngrok.ngrok   then close and reopen this window.' -ForegroundColor Red
  Read-Host 'Press Enter to close'; exit 1
}

$domainFile = Join-Path $Here 'ngrok_domain.txt'
$domain = if (Test-Path $domainFile) { (Get-Content $domainFile -Raw).Trim() } else { '' }
if (-not $domain) {
  $domain = (Read-Host 'Your ngrok static domain (e.g. something.ngrok-free.app)').Trim()
  $domain = $domain -replace '^https?://', '' -replace '/.*$', ''
  Set-Content -Path $domainFile -Value $domain -Encoding ascii
}
if ($domain -notmatch '^[a-z0-9-]+(\.[a-z0-9-]+)*\.ngrok(-free)?\.(app|dev)$') {
  Write-Host "That does not look like an ngrok domain: $domain  (edit or delete ngrok_domain.txt)" -ForegroundColor Red
  Read-Host 'Press Enter to close'; exit 1
}

& $ngrok config check *> $null
if ($LASTEXITCODE -ne 0) {
  Write-Host 'ngrok has no authtoken yet. Run:  ngrok config add-authtoken <your token>   (from the ngrok dashboard)' -ForegroundColor Red
  Read-Host 'Press Enter to close'; exit 1
}

# the site must accept the ngrok host name; same-origin checks stay on
$env:NOOR_ALLOWED_HOSTS = "127.0.0.1,localhost,$domain"
$env:NOOR_PUBLIC_ORIGINS = "https://$domain"
& (Join-Path $Here 'START_NOOR.ps1') -NoBrowser
if (-not (Test-Path (Join-Path $Here '.noor-processes.json'))) { Write-Host 'Noor did not start - nothing to put online.' -ForegroundColor Red; exit 1 }
$cfg = Get-Content (Join-Path $Here 'noor.local.json') -Raw -Encoding utf8 | ConvertFrom-Json

Set-Content -Path (Join-Path $Here 'NOOR_LINK.txt') -Value "https://$domain" -Encoding ascii
Add-Type -Namespace Noor -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[Noor.Power]::SetThreadExecutionState([uint32]2147483649) | Out-Null   # keep the laptop awake while this window is open

Write-Host ''
Write-Host ('=' * 64) -ForegroundColor Green
Write-Host "  NOOR AI IS ONLINE:  https://$domain" -ForegroundColor Green
Write-Host '  Send this link (also saved in NOOR_LINK.txt). It stays the same every time.' -ForegroundColor Green
Write-Host '  First visit shows an ngrok notice page: press "Visit Site".' -ForegroundColor Green
Write-Host ('=' * 64) -ForegroundColor Green
Write-Host 'Keep this window open. Do not close the laptop lid. Ctrl+C stops the link; then run STOP_NOOR.bat.'
& $ngrok http "--domain=$domain" "$($cfg.port)"   # --domain works on older and newer ngrok v3
