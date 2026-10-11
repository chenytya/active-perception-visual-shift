param(
    [string]$SourceRoot='D:\robot_rl\ycb-camera-pilot',
    [string]$OutputDirectory='D:\robot_rl\YCB_Camera_Demo\outputs\ppo_bc_pilot_20261011',
    [switch]$Status
)
$ErrorActionPreference='Stop'
$ppoPython=Join-Path $SourceRoot '.venv\Scripts\python.exe'
$ppoArgs=@((Join-Path $SourceRoot 'scripts\run_ppo_pipeline.py'),'--output-dir',$OutputDirectory)
if ($Status) { $ppoArgs+='--status' }
$env:PYTHONUNBUFFERED='1'
$env:PYTHONIOENCODING='utf-8'
$ErrorActionPreference='Continue'
& $ppoPython @ppoArgs 2>&1 | ForEach-Object { $_.ToString() } |
    Tee-Object -FilePath (Join-Path $PSScriptRoot 'ppo_pipeline_console.log') -Append
exit $LASTEXITCODE
