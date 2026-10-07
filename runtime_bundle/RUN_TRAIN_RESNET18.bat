@echo off
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_resnet18.ps1" -Resume
set "RESULT=%ERRORLEVEL%"
echo Training exited with code %RESULT%.
pause
exit /b %RESULT%
