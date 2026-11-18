# NB-106 pipeline: stage A (NB-106P) -> stage B (NB-106) -> epoch average -> LG-106 -> HO-106.
# Each step runs as its own process (Start-Process -Wait) with stdout/stderr sent to files, and the
# chain checks its exit code.  Windows PowerShell 5.1 turns redirected native stderr into errors, so
# the first version of this script (ErrorActionPreference=Stop, *> redirection) stopped at torch's
# first stderr warning (2026-11-18 23:22); that cannot happen here.
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\run_nb106_chain.ps1 [-From B|eval] [-Test]
param([ValidateSet("A", "B", "eval")][string]$From = "A", [switch]$Test)

$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$py = Join-Path $repo ".venv\Scripts\python.exe"
$out = Join-Path $repo "results\NB-106"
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

if ($Test) {
    # Mechanism check: a step that writes to stderr and exits 0 must not stop the chain.
    Step "test-stderr" @("-c", "`"import sys; print('stdout ok'); sys.stderr.write('a warning on stderr\n')`"")
    Note "test passed"
    exit 0
}

if ($From -eq "A") { Step "nb-106p" @("scripts\run_nb106p.py") }
if ($From -in @("A", "B")) { Step "nb-106" @("scripts\run_nb106.py") }

$run = (Get-ChildItem (Join-Path $repo "results\NB-106\2*\runs\nb-106-*") -Directory | Sort-Object FullName | Select-Object -Last 1).FullName
if (-not $run) { Note "no NB-106 run directory; chain stopped"; exit 1 }
Step "average" @("scripts\average_checkpoints.py", "--run", "`"$run`"")
Step "lg-106" @("scripts\large_gallery_eval.py", "--checkpoint", "`"$run\averaged-epochs-30-89.ckpt`"", "--per-window-channel-normalize",
    "--pre-stimulus-mask-samples", "24", "--subjects", "Xu2025Alljoined/13", "Xu2025Alljoined/20", "Xu2025Alljoined/11",
    "Xu2025Alljoined/5", "--experiment-id", "LG-106")
$lg = (Get-ChildItem (Join-Path $repo "results\LG-106\2*") -Directory | Sort-Object FullName | Select-Object -Last 1).FullName
Step "ho-106" @("scripts\lg_heldout.py", "--model", "NB-079avg=results\LG-091A\20261110T134756998511Z", "--model", "`"NB-106avg=$lg`"",
    "--pair", "NB-106avg:NB-079avg", "--output", "results\LG-compare\HO-106")
Note "evaluation done"
