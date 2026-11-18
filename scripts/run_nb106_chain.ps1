$ErrorActionPreference = "Stop"
$repo = "C:\Users\alext\Documents\BCI\neural-interfaces26-track1"
Set-Location $repo
$py = "$repo\.venv\Scripts\python.exe"
$log = "$repo\results\NB-106\chain.log"
function Note($m) { "$(Get-Date -Format s) $m" | Out-File -Append -Encoding utf8 $log }

Note "stage A (NB-106P) start"
& $py scripts\run_nb106p.py *> "$repo\results\NB-106\nb-106p.log"
if ($LASTEXITCODE -ne 0) { Note "stage A failed ($LASTEXITCODE)"; exit 1 }
Note "stage A done"

Note "stage B (NB-106) start"
& $py scripts\run_nb106.py *> "$repo\results\NB-106\nb-106.log"
if ($LASTEXITCODE -ne 0) { Note "stage B failed ($LASTEXITCODE)"; exit 1 }
Note "stage B done"

$run = (Get-ChildItem "$repo\results\NB-106\2*\runs\nb-106-*" -Directory | Sort-Object FullName | Select-Object -Last 1).FullName
& $py scripts\average_checkpoints.py --run $run *> "$repo\results\NB-106\average.log"
& $py scripts\large_gallery_eval.py --checkpoint "$run\averaged-epochs-30-89.ckpt" --per-window-channel-normalize --pre-stimulus-mask-samples 24 --subjects Xu2025Alljoined/13 Xu2025Alljoined/20 Xu2025Alljoined/11 Xu2025Alljoined/5 --experiment-id LG-106 *> "$repo\results\NB-106\lg-106.log"
$lg = (Get-ChildItem "$repo\results\LG-106\2*" -Directory | Sort-Object FullName | Select-Object -Last 1).FullName
& $py scripts\lg_heldout.py --model NB-079avg=results\LG-091A\20261110T134756998511Z --model NB-106avg=$lg --pair NB-106avg:NB-079avg --output results\LG-compare\HO-106 *> "$repo\results\NB-106\ho-106.log"
Note "evaluation done ($LASTEXITCODE)"
