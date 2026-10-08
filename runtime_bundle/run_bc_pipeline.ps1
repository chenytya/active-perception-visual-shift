param(
    [string]$SourceRoot = 'D:\robot_rl\ycb-camera-pilot',
    [string]$PreparedDirectory = 'D:\robot_rl\YCB_Camera_Demo\prepared\resnet18_rgb224_v1',
    [string]$RecognizerDirectory = 'D:\robot_rl\YCB_Camera_Demo\outputs\resnet18_baseline_seed42_final',
    [string]$OutputDirectory = 'D:\robot_rl\YCB_Camera_Demo\outputs\nbv_bc_seedset_v1',
    [string]$FeatureDevice = 'cuda'
)
$ErrorActionPreference = 'Stop'
$bcPython = Join-Path $SourceRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $bcPython)) { throw "Python missing: $bcPython" }
New-Item -ItemType Directory -Path $OutputDirectory -Force | Out-Null
$env:PYTHONUNBUFFERED = '1'
& $bcPython (Join-Path $SourceRoot 'scripts\run_bc_pipeline.py') `
    --prepared-dir $PreparedDirectory --recognizer-dir $RecognizerDirectory `
    --output-dir $OutputDirectory --device $FeatureDevice `
    --config (Join-Path $SourceRoot 'configs\bc.yaml') 2>&1 |
    Tee-Object -FilePath (Join-Path $OutputDirectory 'console.log') -Append
exit $LASTEXITCODE
