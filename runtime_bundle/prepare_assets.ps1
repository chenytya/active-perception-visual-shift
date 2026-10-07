param([string]$Manifest = '')
$ErrorActionPreference = 'Stop'
$bundleRoot = $PSScriptRoot
if (-not $Manifest) { $Manifest = Join-Path $bundleRoot 'assets\selected_assets.json' }
$commandLine = '/d /s /c ""D:\IsaacSim\6.1.0\python.bat" "{0}" --manifest "{1}""' -f (Join-Path $bundleRoot 'scripts\prepare_collection_assets.py'), $Manifest
$env:PYTHONUNBUFFERED = '1'
$process = Start-Process -FilePath $env:ComSpec -ArgumentList $commandLine `
    -WorkingDirectory $bundleRoot -RedirectStandardOutput (Join-Path $bundleRoot 'assets\conversion.log') `
    -RedirectStandardError (Join-Path $bundleRoot 'assets\conversion_error.log') -WindowStyle Hidden -PassThru
$null = $process.Handle
while (-not $process.WaitForExit(1000)) { }
$process.WaitForExit()
Write-Host "Asset preparation exit code: $($process.ExitCode)"
if ($process.ExitCode -ne 0) { Get-Content -LiteralPath (Join-Path $bundleRoot 'assets\conversion_error.log') -Tail 20 }
exit $process.ExitCode
