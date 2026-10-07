@echo off
setlocal
cd /d "%~dp0"
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_collection_v2.ps1" -Resume
set "COLLECTION_EXIT_CODE=%ERRORLEVEL%"
echo.
echo Collection exit code: %COLLECTION_EXIT_CODE%
pause
exit /b %COLLECTION_EXIT_CODE%
