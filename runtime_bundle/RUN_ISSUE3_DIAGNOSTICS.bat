@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_issue3_diagnostics.ps1" %*
pause
