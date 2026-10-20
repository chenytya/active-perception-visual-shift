param(
    [string]$SourceRoot = 'D:\robot_rl\ycb-camera-pilot',
    [string]$V1Directory = 'D:\robot_rl\YCB_Camera_Demo\outputs\nbv_bc_seedset_v1',
    [string]$V2Directory = 'D:\robot_rl\YCB_Camera_Demo\outputs\issue3_bc_oof_v2_20261008',
    [string]$OutputDirectory = 'D:\robot_rl\YCB_Camera_Demo\outputs\issue3_diagnostics_20261008'
)
$ErrorActionPreference = 'Stop'
$diagnosticPython = Join-Path $SourceRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $diagnosticPython)) { throw 'Project Python is missing.' }
$diagnosticOutput = [IO.Path]::GetFullPath($OutputDirectory).TrimEnd('\', '/')
$diagnosticComparison = [StringComparison]::OrdinalIgnoreCase
foreach ($diagnosticInput in @($V1Directory, $V2Directory)) {
    $diagnosticSource = [IO.Path]::GetFullPath($diagnosticInput).TrimEnd('\', '/')
    if ($diagnosticOutput.Equals($diagnosticSource, $diagnosticComparison) -or
        $diagnosticOutput.StartsWith($diagnosticSource + '\', $diagnosticComparison) -or
        $diagnosticSource.StartsWith($diagnosticOutput + '\', $diagnosticComparison)) {
        throw 'Output must be separate from both archived experiments.'
    }
}
if ((Test-Path -LiteralPath $OutputDirectory) -and
    -not (Test-Path -LiteralPath (Join-Path $OutputDirectory 'diagnostic_recipe.json'))) {
    $diagnosticUnexpected = @(Get-ChildItem -LiteralPath $OutputDirectory -Force |
        Where-Object { $_.Name -notin @('stop', 'oracle', 'data', 'console.log') })
    if ($diagnosticUnexpected.Count -gt 0) { throw 'Unclaimed diagnostic output files exist.' }
}
New-Item -ItemType Directory -Path $OutputDirectory -Force | Out-Null
$env:PYTHONUNBUFFERED = '1'
$ErrorActionPreference = 'Continue'
& $diagnosticPython (Join-Path $SourceRoot 'scripts\run_issue3_diagnostics.py') `
    --v1-dir $V1Directory --v2-root $V2Directory --output-dir $OutputDirectory 2>&1 |
    ForEach-Object { $_.ToString() } |
    Tee-Object -FilePath (Join-Path $OutputDirectory 'console.log') -Append
exit $LASTEXITCODE
