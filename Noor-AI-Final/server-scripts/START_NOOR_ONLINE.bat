@echo off
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0START_NOOR_ONLINE.ps1" %*
echo.
pause
