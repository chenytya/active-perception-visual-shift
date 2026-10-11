@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_ppo_pipeline.ps1" -Status
pause
