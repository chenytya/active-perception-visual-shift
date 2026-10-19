param([string[]]$Classes = @('can','bowl','camera','laptop'))
# Render candidate previews one class per Isaac Sim session, so RTX resources do not accumulate across ~100 assets.
$ErrorActionPreference = 'Stop'
foreach ($cls in $Classes) {
    $manifest = "D:\robot_rl\YCB_Camera_Demo\assets\candidates_diversity_v3_preview_$cls.json"
    $out = "D:\robot_rl\YCB_Camera_Demo\outputs\qa_diversity_v3_preview_${cls}_20261019"
    New-Item -ItemType Directory -Path $out -Force | Out-Null
    $resume = if (Test-Path (Join-Path $out 'run_recipe.json')) { ' --resume' } else { '' }
    $env:PYTHONUNBUFFERED = '1'
    $args = '/d /s /c ""D:\IsaacSim\6.1.0\python.bat" "D:\robot_rl\ycb-camera-pilot\scripts\collect_six_class_dataset.py" --manifest "' + $manifest + '" --output-dir "' + $out + '" --preview-only' + $resume + '"'
    $p = Start-Process -FilePath $env:ComSpec -ArgumentList $args -WorkingDirectory 'D:\robot_rl\ycb-camera-pilot' `
        -RedirectStandardOutput (Join-Path $out 'run.log') -RedirectStandardError (Join-Path $out 'error.log') -WindowStyle Hidden -PassThru
    $null = $p.Handle
    $p.WaitForExit()
    $saved = (Select-String -Path (Join-Path $out 'run.log') -Pattern 'SAVED|REUSED').Count
    Write-Host "$cls exit=$($p.ExitCode) groups=$saved"
}
