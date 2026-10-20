param(
    [ValidateSet('robustness','task_views')][string]$Stage='robustness',
    [string]$SourceRoot='D:\robot_rl\ycb-camera-pilot',
    [string]$OutputRoot='D:\robot_rl\YCB_Camera_Demo\outputs',
    [switch]$Status
)
$ErrorActionPreference='Stop'
$roadmapPython=Join-Path $SourceRoot '.venv\Scripts\python.exe'
$roadmapScript=if ($Stage -eq 'robustness') {'run_robustness_evaluation.py'} else {'run_task_view_pilot.py'}
$roadmapOutput=Join-Path $OutputRoot ($Stage+'_20261012')
$roadmapArguments=@((Join-Path $SourceRoot ('scripts\'+$roadmapScript)), '--output-dir', $roadmapOutput)
if ($Status) {$roadmapArguments+='--status'}
$env:PYTHONUNBUFFERED='1'
$env:PYTHONIOENCODING='utf-8'
$ErrorActionPreference='Continue'
& $roadmapPython @roadmapArguments 2>&1 | ForEach-Object {$_.ToString()} |
    Tee-Object -FilePath (Join-Path $PSScriptRoot ($Stage+'_console.log')) -Append
exit $LASTEXITCODE
