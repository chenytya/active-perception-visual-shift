param(
    [string]$SourceRoot = 'D:\robot_rl\ycb-camera-pilot',
    [string]$BaselineDirectory = 'D:\robot_rl\YCB_Camera_Demo\outputs\nbv_bc_seedset_v1',
    [string]$Checkpoint = 'D:\robot_rl\YCB_Camera_Demo\outputs\resnet18_baseline_seed42_final\best.pt',
    [string]$ImageNetWeights = 'C:\Users\PC\.cache\torch\hub\checkpoints\resnet18-f37072fd.pth',
    [string]$OutputDirectory = 'D:\robot_rl\YCB_Camera_Demo\outputs\issue3_bc_oof_v2_20261008'
)
$ErrorActionPreference = 'Stop'
$issue3Python = Join-Path $SourceRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $issue3Python)) { throw "Python missing: $issue3Python" }
$issue3Baseline = [IO.Path]::GetFullPath($BaselineDirectory).TrimEnd('\', '/')
$issue3Output = [IO.Path]::GetFullPath($OutputDirectory).TrimEnd('\', '/')
$issue3Comparison = [StringComparison]::OrdinalIgnoreCase
if ($issue3Output.Equals($issue3Baseline, $issue3Comparison) -or
    $issue3Output.StartsWith($issue3Baseline + '\', $issue3Comparison) -or
    $issue3Baseline.StartsWith($issue3Output + '\', $issue3Comparison)) {
    throw 'Output must be separate from the baseline directory.'
}
if ((Test-Path -LiteralPath $OutputDirectory) -and
    -not (Test-Path -LiteralPath (Join-Path $OutputDirectory 'issue3_recipe.json'))) {
    $issue3Unexpected = @(Get-ChildItem -LiteralPath $OutputDirectory -Force |
        Where-Object { $_.Name -notin @('console.log', 'console.stderr.log') })
    if ($issue3Unexpected.Count -gt 0) { throw 'Output files exist without an Issue3 recipe.' }
}
New-Item -ItemType Directory -Path $OutputDirectory -Force | Out-Null
$env:PYTHONUNBUFFERED = '1'
# Windows PowerShell 5.1 represents normal Python stderr logging as ErrorRecords.
# Keep the stream visible and use the process exit code to determine failure.
$ErrorActionPreference = 'Continue'
& $issue3Python (Join-Path $SourceRoot 'scripts\run_issue3_oof.py') `
    --baseline-dir $BaselineDirectory --checkpoint $Checkpoint --imagenet-weights $ImageNetWeights `
    --output-dir $OutputDirectory --config (Join-Path $SourceRoot 'configs\issue3_oof.yaml') 2>&1 |
    ForEach-Object { $_.ToString() } |
    Tee-Object -FilePath (Join-Path $OutputDirectory 'console.log') -Append
exit $LASTEXITCODE
