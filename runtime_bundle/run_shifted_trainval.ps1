param(
    [string]$SourceRoot='D:\robot_rl\ycb-camera-pilot',
    [string]$OutputDirectory='D:\robot_rl\YCB_Camera_Demo\outputs\shifted_trainval_20261013',
    [switch]$Resume,
    [int]$LimitGroups=0
)
$ErrorActionPreference='Stop'
$isaacPython='D:\IsaacSim\6.1.0\python.bat'
if (-not (Test-Path -LiteralPath $isaacPython -PathType Leaf)) { Write-Error "Isaac Sim Python not found: $isaacPython"; exit 1 }
New-Item -ItemType Directory -Path $OutputDirectory -Force | Out-Null
$suffix=''
if ($Resume) { $suffix+=' --resume' }
if ($LimitGroups -gt 0) { $suffix+=" --limit-groups $LimitGroups" }
$stamp=Get-Date -Format 'yyyyMMdd_HHmmss_fff'
$stdoutLog=Join-Path $OutputDirectory ('run_'+$stamp+'.log')
$stderrLog=Join-Path $OutputDirectory ('error_'+$stamp+'.log')
$commandLine='/d /s /c ""{0}" "{1}" --output-dir "{2}"{3}"' -f $isaacPython,(Join-Path $SourceRoot 'scripts\collect_shifted_trainval.py'),$OutputDirectory,$suffix
$env:PYTHONUNBUFFERED='1'
Write-Host "Output / live logs: $OutputDirectory"
$process=Start-Process -FilePath $env:ComSpec -ArgumentList $commandLine -WorkingDirectory $SourceRoot `
    -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog -WindowStyle Hidden -PassThru
$null=$process.Handle
while (-not $process.WaitForExit(1000)) { }
$process.WaitForExit()
$exitCode=$process.ExitCode
if ($exitCode -eq 0) { Write-Host "COMPLETE: $OutputDirectory" }
else { Write-Host "FAILED ($exitCode): $OutputDirectory"; Get-Content -LiteralPath $stderrLog -Tail 25 }
exit $exitCode
