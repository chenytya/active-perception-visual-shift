param(
    [string]$SourceRoot='D:\robot_rl\ycb-camera-pilot',
    [string]$Config='D:\robot_rl\ycb-camera-pilot\configs\methodology_v2.yaml',
    [string]$OutputRoot='D:\robot_rl\YCB_Camera_Demo\outputs\methodology_v2_20261019',
    [string]$Stage='all',
    [string[]]$PpoVariant=@(),
    [switch]$Status
)
# Methodology v2 (docs/methodology_v2.md): strict OOF features, unified oracle, 2x2 PPO.
# 'all' runs prepare through benchmark (all four PPO variants); it never runs the final test.
$ErrorActionPreference='Stop'
$python=Join-Path $SourceRoot '.venv\Scripts\python.exe'
$arguments=@((Join-Path $SourceRoot 'scripts\run_shift_pipeline.py'), '--config', $Config, '--output-root', $OutputRoot, '--stage', $Stage)
foreach ($variant in $PpoVariant) { $arguments+=@('--ppo-variant', $variant) }
if ($Status) {$arguments+='--status'}
$env:PYTHONUNBUFFERED='1'
$env:PYTHONIOENCODING='utf-8'
$ErrorActionPreference='Continue'
& $python @arguments 2>&1 | ForEach-Object {$_.ToString()} |
    Tee-Object -FilePath (Join-Path $PSScriptRoot 'methodology_v2_console.log') -Append
exit $LASTEXITCODE
