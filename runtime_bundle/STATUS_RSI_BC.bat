@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_rsi_bc_loop.ps1" -Status
pause
