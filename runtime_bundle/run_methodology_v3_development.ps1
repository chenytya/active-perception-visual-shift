param(
    [string]$OutputDirectory = 'D:\robot_rl\YCB_Camera_Demo\outputs\methodology_v3_development_balanced_20261020',
    [string[]]$Classes = @('mug','bottle','can','bowl','camera','laptop')
)
# Render the 24 methodology-v3 development objects (Normal only, 10 starts), one Isaac Sim session
# per class, then finalize with the project venv (dataset index + quality report).
$ErrorActionPreference = 'Stop'
$src = 'D:\robot_rl\ycb-camera-pilot'
New-Item -ItemType Directory -Path $OutputDirectory -Force | Out-Null
$env:PYTHONUNBUFFERED = '1'
foreach ($cls in $Classes) {
    $stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
    $arguments = '/d /s /c ""D:\IsaacSim\6.1.0\python.bat" "' + $src + '\scripts\collect_methodology_v3.py" --output-dir "' + $OutputDirectory + '" --classes ' + $cls + '"'
    $p = Start-Process -FilePath $env:ComSpec -ArgumentList $arguments -WorkingDirectory $src `
        -RedirectStandardOutput (Join-Path $OutputDirectory "run_${cls}_$stamp.log") -RedirectStandardError (Join-Path $OutputDirectory "error_${cls}_$stamp.log") -WindowStyle Hidden -PassThru
    $null = $p.Handle
    $p.WaitForExit()
    $line = Select-String -Path (Join-Path $OutputDirectory "run_${cls}_$stamp.log") -Pattern 'RENDERED batch' | Select-Object -Last 1
    Write-Host "$cls exit=$($p.ExitCode) $($line.Line)"
    if ($p.ExitCode -ne 0) { Get-Content (Join-Path $OutputDirectory "error_${cls}_$stamp.log") -Tail 15; exit $p.ExitCode }
}
& (Join-Path $src '.venv\Scripts\python.exe') (Join-Path $src 'scripts\collect_methodology_v3.py') --output-dir $OutputDirectory --finalize
exit $LASTEXITCODE
