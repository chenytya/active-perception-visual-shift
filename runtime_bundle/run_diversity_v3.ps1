param(
    [ValidateSet('trainval','final_test')][string]$Group = 'trainval',
    [string]$OutputDirectory = '',
    [string[]]$Classes = @('mug','bottle','can','bowl','camera','laptop'),
    [switch]$Pilot
)
# Render new diversity-v3 objects, one Isaac Sim session per class (RTX resources do not
# accumulate), then finalize with the project venv (index + quality report).
$ErrorActionPreference = 'Stop'
$src = 'D:\robot_rl\ycb-camera-pilot'
if (-not $OutputDirectory) {
    $OutputDirectory = if ($Pilot) { 'D:\robot_rl\YCB_Camera_Demo\outputs\diversity_v3_pilot_20261019' }
                       else { "D:\robot_rl\YCB_Camera_Demo\outputs\diversity_v3_${Group}_20261019" }
}
New-Item -ItemType Directory -Path $OutputDirectory -Force | Out-Null
$pilotFlag = if ($Pilot) { ' --pilot' } else { '' }
$env:PYTHONUNBUFFERED = '1'
foreach ($cls in $Classes) {
    $stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
    $arguments = '/d /s /c ""D:\IsaacSim\6.1.0\python.bat" "' + $src + '\scripts\collect_diversity_v3.py" --group ' + $Group + ' --output-dir "' + $OutputDirectory + '" --classes ' + $cls + $pilotFlag + '"'
    $p = Start-Process -FilePath $env:ComSpec -ArgumentList $arguments -WorkingDirectory $src `
        -RedirectStandardOutput (Join-Path $OutputDirectory "run_${cls}_$stamp.log") -RedirectStandardError (Join-Path $OutputDirectory "error_${cls}_$stamp.log") -WindowStyle Hidden -PassThru
    $null = $p.Handle
    $p.WaitForExit()
    $line = Select-String -Path (Join-Path $OutputDirectory "run_${cls}_$stamp.log") -Pattern 'RENDERED batch' | Select-Object -Last 1
    Write-Host "$cls exit=$($p.ExitCode) $($line.Line)"
    if ($p.ExitCode -ne 0) { Get-Content (Join-Path $OutputDirectory "error_${cls}_$stamp.log") -Tail 15; exit $p.ExitCode }
}
$finalArgs = @("$src\scripts\collect_diversity_v3.py", '--group', $Group, '--output-dir', $OutputDirectory, '--finalize')
if ($Pilot) { $finalArgs += '--pilot' }
& "$src\.venv\Scripts\python.exe" @finalArgs
exit $LASTEXITCODE
