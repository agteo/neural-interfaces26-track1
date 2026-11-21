# One-off (2026-11-21): the NB-115V run started 03:34 UTC was killed at epoch ~78 when its gate was stopped.
# Resume it from last.ckpt, then average, evaluate and gate it, then run final_day_chain.ps1 -SkipV
# (which reads the gate verdict and continues with option 2 and the F members).
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\resume_v_then_final_day.ps1
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$py = Join-Path $repo ".venv\Scripts\python.exe"
$out = Join-Path $repo "results\chain-final-day"
$log = Join-Path $out "chain.log"
function Note($m) { $line = "$((Get-Date).ToUniversalTime().ToString('s'))Z $m"; $line | Out-File -Append -Encoding utf8 $log }
function Step($name, [string[]]$arguments) {
    Note "$name start"
    $p = Start-Process -FilePath $py -ArgumentList $arguments -WorkingDirectory $repo -Wait -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $out "$name.out.log") -RedirectStandardError (Join-Path $out "$name.err.log")
    Note "$name exit $($p.ExitCode)"
    return $p.ExitCode
}
$run = (Get-ChildItem (Join-Path $repo "results\NB-115V\20261121T033415581029Z\runs\*") -Directory | Select-Object -First 1).FullName
$ok = ((Step "v-resume" @("scripts\run_nb115.py", "--stage", "V", "--resume", "`"$run\last.ckpt`"")) -eq 0) -and
      ((Step "v-average" @("scripts\average_checkpoints.py", "--run", "`"$run`"")) -eq 0) -and
      ((Step "lg-NB-115V" @("scripts\large_gallery_eval.py", "--checkpoint", "`"$run\averaged-epochs-30-89.ckpt`"",
            "--per-window-channel-normalize", "--pre-stimulus-mask-samples", "24", "--experiment-id", "LG-NB-115V",
            "--subjects", "Xu2025Alljoined/13", "Xu2025Alljoined/20", "Xu2025Alljoined/11", "Xu2025Alljoined/5")) -eq 0) -and
      ((Step "v-gate" @("scripts\nb115_gate.py")) -eq 0)
Note "resumed V done (ok=$ok); handing over to final_day_chain.ps1 -SkipV"
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $repo "scripts\final_day_chain.ps1") -SkipV
