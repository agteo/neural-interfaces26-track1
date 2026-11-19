# NB-107 then NB-106F, sequentially (never two trainings at once). For each: smoke test, full
# training, epoch 30-89 average, large-gallery eval, held-out scoring. Same Start-Process -Wait
# step mechanism as run_nb106_chain.ps1 (Windows PowerShell 5.1 stderr bug, see NB-106.md).
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\run_nb107_106f_chain.ps1 [-Only 107|106F]
param([ValidateSet("both", "107", "106F")][string]$Only = "both")

$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$py = Join-Path $repo ".venv\Scripts\python.exe"
$out = Join-Path $repo "results\chain-107-106F"
New-Item -ItemType Directory -Force $out | Out-Null
$log = Join-Path $out "chain.log"
function Note($m) { "$(Get-Date -Format s) $m" | Out-File -Append -Encoding utf8 $log }

function Step($name, [string[]]$arguments) {
    Note "$name start"
    $p = Start-Process -FilePath $py -ArgumentList $arguments -WorkingDirectory $repo -Wait -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $out "$name.out.log") -RedirectStandardError (Join-Path $out "$name.err.log")
    Note "$name exit $($p.ExitCode)"
    return ($p.ExitCode -eq 0)
}

function Latest($pattern) {
    (Get-ChildItem $pattern -Directory -ErrorAction SilentlyContinue | Sort-Object FullName | Select-Object -Last 1).FullName
}

function Pipeline($id, $launcher, [string[]]$subjects, [string[]]$hoArgs) {
    $smoke = Join-Path $repo "results\$id-smoke"
    if (-not (Step "$id-smoke" @($launcher, "--epochs", "1", "--limit-train-batches", "20", "--limit-val-batches", "5",
                "--output", "`"$smoke`""))) { Note "$id smoke failed; skipping $id"; return }
    Remove-Item -Recurse -Force $smoke
    if (-not (Step "$id-train" @($launcher))) { Note "$id training failed; skipping its eval"; return }
    $run = Latest (Join-Path $repo "results\$id\2*\runs\*")
    if (-not $run) { Note "no $id run directory"; return }
    if (-not (Step "$id-average" @("scripts\average_checkpoints.py", "--run", "`"$run`""))) { return }
    $lgArgs = @("scripts\large_gallery_eval.py", "--checkpoint", "`"$run\averaged-epochs-30-89.ckpt`"",
        "--per-window-channel-normalize", "--pre-stimulus-mask-samples", "24", "--experiment-id", "LG-$id")
    if ($subjects) { $lgArgs += @("--subjects") + $subjects }
    if (-not (Step "lg-$id" $lgArgs)) { return }
    $lg = Latest (Join-Path $repo "results\LG-$id\2*")
    Step "ho-$id" ($hoArgs + @("--model", "`"$id=$lg`"")) | Out-Null
}

$four = @("Xu2025Alljoined/13", "Xu2025Alljoined/20", "Xu2025Alljoined/11", "Xu2025Alljoined/5")
if ($Only -in @("both", "107")) {
    Pipeline "NB-107" "scripts\run_nb107.py" $four @("scripts\lg_heldout.py",
        "--model", "NB-079avg=results\LG-091A\20261110T134756998511Z",
        "--model", "NB-105avg=results\LG-105\20261118T150736055241Z",
        "--model", "NB-106avg=results\LG-106\20261118T184032371651Z",
        "--pair", "NB-107:NB-079avg", "--pair", "NB-107:NB-105avg", "--pair", "NB-107:NB-106avg",
        "--output", "results\LG-compare\HO-107")
}
# NB-106F trains on one reserved test participant, so it is scored on validation participants /13, /20 only
# (as LG-085/LG-086B were), against the NB-085 and NB-079 averages.
if ($Only -in @("both", "106F")) {
    Pipeline "NB-106F" "scripts\run_nb106f.py" @("Xu2025Alljoined/13", "Xu2025Alljoined/20") @("scripts\lg_heldout.py",
        "--model", "NB-085avg=results\LG-086B\20261110T080758583762Z",
        "--model", "NB-079avg2p=results\LG-086A\20261110T075728831303Z",
        "--pair", "NB-106F:NB-085avg", "--pair", "NB-106F:NB-079avg2p",
        "--output", "results\LG-compare\HO-106F")
}
Note "chain done"
