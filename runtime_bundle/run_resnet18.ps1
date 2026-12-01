param(
    [string]$SourceRoot = 'D:\robot_rl\ycb-camera-pilot',
    [string]$DataRoot = 'D:\robot_rl\YCB_Camera_Demo\outputs\six_class_v2_7200_20261007',
    [string]$PreparedDirectory = 'D:\robot_rl\YCB_Camera_Demo\prepared\resnet18_rgb224_v1',
    [string]$OutputDirectory = 'D:\robot_rl\YCB_Camera_Demo\outputs\resnet18_baseline_seed42_final',
    [switch]$PrepareOnly,
    [switch]$Resume
)
$ErrorActionPreference = 'Stop'
$trainingPython = Join-Path $SourceRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $trainingPython)) { throw "Training Python missing: $trainingPython" }
$env:PYTHONUNBUFFERED = '1'
& $trainingPython (Join-Path $SourceRoot 'scripts\prepare_resnet18_data.py') --source-root $DataRoot --output-dir $PreparedDirectory --image-size 224
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
if ($PrepareOnly) { exit 0 }
$trainingArgs = @((Join-Path $SourceRoot 'scripts\train_resnet18.py'), '--prepared-dir', $PreparedDirectory, '--output-dir', $OutputDirectory, '--device', 'cuda')
if ($Resume) { $trainingArgs += '--resume' }
& $trainingPython @trainingArgs
exit $LASTEXITCODE
