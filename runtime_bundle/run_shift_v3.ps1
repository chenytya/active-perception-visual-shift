param(
    [string]$SourceRoot='D:\robot_rl\ycb-camera-pilot',
    [string]$OutputRoot='D:\robot_rl\YCB_Camera_Demo\outputs\shift_v3_20261013',
    [string]$Stage='all',
    [switch]$Status
)
$ErrorActionPreference='Stop'
$python=Join-Path $SourceRoot '.venv\Scripts\python.exe'
$arguments=@((Join-Path $SourceRoot 'scripts\run_shift_pipeline.py'), '--output-root', $OutputRoot, '--stage', $Stage)
if ($Status) {$arguments+='--status'}
$env:PYTHONUNBUFFERED='1'
$env:PYTHONIOENCODING='utf-8'
$ErrorActionPreference='Continue'
& $python @arguments 2>&1 | ForEach-Object {$_.ToString()} |
    Tee-Object -FilePath (Join-Path $PSScriptRoot 'shift_v3_console.log') -Append
exit $LASTEXITCODE
