@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_bc_pipeline.ps1" %*
pause
