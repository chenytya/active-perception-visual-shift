param([switch]$PreviewOnly, [string]$Manifest = '', [string]$OutputDirectory = '', [switch]$Resume, [string[]]$InstanceIds = @())
$ErrorActionPreference = 'Stop'
$bundleRoot = $PSScriptRoot
$isaacPython = 'D:\IsaacSim\6.1.0\python.bat'
if (-not $Manifest) { $Manifest = Join-Path $bundleRoot 'assets\frozen_assets_v2.json' }
if (-not $OutputDirectory) {
    if ($PreviewOnly) { $OutputDirectory = Join-Path $bundleRoot ('outputs\qa_v2_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff')) }
    else { $OutputDirectory = Join-Path $bundleRoot 'outputs\six_class_v2_7200_20261007' }
}
New-Item -ItemType Directory -Path $OutputDirectory -Force | Out-Null
$name = if ($PreviewOnly) { 'qa_v2_latest.txt' } else { 'six_class_v2_latest.txt' }
Set-Content -LiteralPath (Join-Path $bundleRoot $name) -Value $OutputDirectory -Encoding utf8
$suffix = ''
if ($PreviewOnly) { $suffix += ' --preview-only' }
if ($Resume) { $suffix += ' --resume' }
if ($InstanceIds.Count -gt 0) {
    foreach ($identifier in $InstanceIds) { if ($identifier -notmatch '^(objaverse_)?[a-f0-9]{32}$') { throw 'Invalid instance identifier.' } }
    $suffix += ' --instance-ids ' + ($InstanceIds -join ' ')
}
$commandLine = '/d /s /c ""{0}" "{1}" --manifest "{2}" --output-dir "{3}"{4}"' -f $isaacPython,(Join-Path $bundleRoot 'scripts\collect_six_class_dataset.py'),$Manifest,$OutputDirectory,$suffix
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
$stdoutLog = Join-Path $OutputDirectory ('run_' + $stamp + '.log')
$stderrLog = Join-Path $OutputDirectory ('error_' + $stamp + '.log')
$env:PYTHONUNBUFFERED = '1'
Write-Host "Output / live logs: $OutputDirectory"
$process = Start-Process -FilePath $env:ComSpec -ArgumentList $commandLine -WorkingDirectory $bundleRoot -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog -WindowStyle Hidden -PassThru
$null = $process.Handle
$timer = [System.Diagnostics.Stopwatch]::StartNew()
while (-not $process.WaitForExit(1000)) {
    if ([int]$timer.Elapsed.TotalSeconds % 15 -eq 0) {
        $statusPath = Join-Path $OutputDirectory 'status.json'
        if (Test-Path -LiteralPath $statusPath) {
            try {
                $status = Get-Content -LiteralPath $statusPath -Raw | ConvertFrom-Json
                Write-Host ("{0}s: {1}; groups {2}/{3}; images {4}/{5}; reused {6}" -f [int]$timer.Elapsed.TotalSeconds,$status.state,$status.completed_groups,$status.expected_groups,$status.indexed_images,$status.expected_images,$status.resumed_groups)
            } catch { Write-Host 'Status update in progress.' }
        }
    }
}
$process.WaitForExit()
$nativeExit = $process.ExitCode
& $isaacPython (Join-Path $bundleRoot 'scripts\finalize_collection_run.py') --output-dir $OutputDirectory --process-exit-code $nativeExit
$exitCode = $LASTEXITCODE
if ($exitCode -eq 0) { Write-Host "COMPLETE: $OutputDirectory" }
else { Write-Host "FAILED: $OutputDirectory"; Get-Content -LiteralPath $stderrLog -Tail 25 }
exit $exitCode
