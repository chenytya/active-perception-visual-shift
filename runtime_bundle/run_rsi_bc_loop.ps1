param(
    [string]$SourceRoot = 'D:\robot_rl\ycb-camera-pilot',
    [string]$V2Directory = 'D:\robot_rl\YCB_Camera_Demo\outputs\issue3_bc_oof_v2_20261008',
    [string]$OutputDirectory = 'D:\robot_rl\YCB_Camera_Demo\outputs\rsi_bc_loop_recovered_20261009',
    [switch]$Status,
    [switch]$Pause
)
$ErrorActionPreference = 'Stop'
$rsiPython = Join-Path $SourceRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $rsiPython)) { throw 'Project Python is missing.' }
$rsiScript = Join-Path $SourceRoot 'scripts\run_rsi_bc_loop.py'
$rsiArgs = @($rsiScript, '--v2-root', $V2Directory, '--output-dir', $OutputDirectory)
if ($Status) { $rsiArgs += '--status' }
if ($Pause) { $rsiArgs += '--pause' }
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONIOENCODING = 'utf-8'
$ErrorActionPreference = 'Continue'
& $rsiPython @rsiArgs 2>&1 |
    ForEach-Object { $_.ToString() } |
    Tee-Object -FilePath (Join-Path $PSScriptRoot 'rsi_bc_loop_console.log') -Append
exit $LASTEXITCODE
