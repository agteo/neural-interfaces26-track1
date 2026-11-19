# One screening run: smoke test, full training, epoch 30-89 average, 4-participant large-gallery eval,
# held-out scoring vs the NB-079 average. Start-Process -Wait steps (PowerShell 5.1 stderr bug, NB-106.md).
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\run_screen_chain.ps1 -Id NB-111 -Launcher scripts\run_nb111.py
#   Resume an interrupted training (skips the smoke test): add -Resume results\NB-113\<stamp>\runs\<run>\last.ckpt
param([Parameter(Mandatory)][string]$Id, [Parameter(Mandatory)][string]$Launcher, [string]$Resume = "")

$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$py = Join-Path $repo ".venv\Scripts\python.exe"
$out = Join-Path $repo "results\chain-$Id"
New-Item -ItemType Directory -Force $out | Out-Null
$log = Join-Path $out "chain.log"
function Note($m) { "$(Get-Date -Format s) $m" | Out-File -Append -Encoding utf8 $log }
function Step($name, [string[]]$arguments) {
    Note "$name start"
    $p = Start-Process -FilePath $py -ArgumentList $arguments -WorkingDirectory $repo -Wait -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $out "$name.out.log") -RedirectStandardError (Join-Path $out "$name.err.log")
    Note "$name exit $($p.ExitCode)"
    if ($p.ExitCode -ne 0) { Note "$name failed; chain stopped"; exit 1 }
}
function Latest($pattern) { (Get-ChildItem $pattern -Directory -ErrorAction SilentlyContinue | Sort-Object FullName | Select-Object -Last 1).FullName }

if ($Resume) {
    Step "train-resume" @($Launcher, "--resume", "`"$Resume`"")
} else {
    $smoke = Join-Path $repo "results\$Id-smoke"
    Step "smoke" @($Launcher, "--epochs", "1", "--limit-train-batches", "20", "--limit-val-batches", "5", "--output", "`"$smoke`"")
    Remove-Item -Recurse -Force $smoke
    Step "train" @($Launcher)
}
$run = Latest (Join-Path $repo "results\$Id\2*\runs\*")
if (-not $run) { Note "no run directory; chain stopped"; exit 1 }
Step "average" @("scripts\average_checkpoints.py", "--run", "`"$run`"")
Step "lg" @("scripts\large_gallery_eval.py", "--checkpoint", "`"$run\averaged-epochs-30-89.ckpt`"", "--per-window-channel-normalize",
    "--pre-stimulus-mask-samples", "24", "--subjects", "Xu2025Alljoined/13", "Xu2025Alljoined/20", "Xu2025Alljoined/11",
    "Xu2025Alljoined/5", "--experiment-id", "LG-$Id")
$lg = Latest (Join-Path $repo "results\LG-$Id\2*")
Step "ho" @("scripts\lg_heldout.py", "--model", "NB-079avg=results\LG-091A\20261110T134756998511Z", "--model", "`"$Id=$lg`"",
    "--pair", "${Id}:NB-079avg", "--output", "results\LG-compare\HO-$Id")
Note "chain done"
