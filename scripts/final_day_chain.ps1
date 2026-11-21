# Final-day chain (2026-11-21), NB-115 + ENS-009. One GPU job at a time (low-RAM laptop).
#   1. prepare_nb115.py (CPU, minutes)
#   2. NB-115V: smoke test, train (~1.5 h), epoch 30-89 average, 4-participant large-gallery eval
#   3. nb115_gate.py: V and E11+V scored on T100b (verdict PASS/FAIL, predeclared)
#   4. final_ensembles.py: option 2 (E11b / E22), built and scored, winner packaged + replayed (~30-45 min)
#   5. NB-115F seeds 34, 35, 36 (each ~1.5 h + eval) -- each starts only before -CutoffUtc; trained whatever the gate says
#   6. if the gate passed: package E11 + completed NB-115F members and replay-test it
# Log: results\chain-final-day\chain.log ; summary: results\chain-final-day\summary.txt
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\final_day_chain.ps1
#   options: -SkipV (go straight to F; gate then reads an existing verdict or stays UNKNOWN), -SkipE11b, -Seeds 34,35
param([string]$CutoffUtc = "2026-11-21T18:30:00Z", [int[]]$Seeds = @(34, 35, 36), [switch]$SkipV, [switch]$SkipE11b)

$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$py = Join-Path $repo ".venv\Scripts\python.exe"
$out = Join-Path $repo "results\chain-final-day"
New-Item -ItemType Directory -Force $out | Out-Null
$log = Join-Path $out "chain.log"
$cutoff = [DateTime]::Parse($CutoffUtc).ToUniversalTime()
# Out-File + Write-Host only: anything written to the output stream would leak into Step's return value.
function Note($m) { $line = "$((Get-Date).ToUniversalTime().ToString('s'))Z $m"; $line | Out-File -Append -Encoding utf8 $log; Write-Host $line }
function Step($name, [string[]]$arguments) {
    Note "$name start"
    $p = Start-Process -FilePath $py -ArgumentList $arguments -WorkingDirectory $repo -Wait -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $out "$name.out.log") -RedirectStandardError (Join-Path $out "$name.err.log")
    Note "$name exit $($p.ExitCode)"
    return $p.ExitCode
}
function Latest($pattern) { (Get-ChildItem $pattern -Directory -ErrorAction SilentlyContinue | Sort-Object FullName | Select-Object -Last 1).FullName }
function Lg($id, $run, [string[]]$subjects) {
    $a = @("scripts\large_gallery_eval.py", "--checkpoint", "`"$run\averaged-epochs-30-89.ckpt`"", "--per-window-channel-normalize",
        "--pre-stimulus-mask-samples", "24", "--experiment-id", "LG-$id")
    if ($subjects) { $a += @("--subjects") + $subjects }
    return (Step "lg-$id" $a)
}

Note "final-day chain start; cutoff for starting a final member $($cutoff.ToString('s'))Z"
if ((Step "prep" @("scripts\prepare_nb115.py")) -ne 0) { Note "prep failed; chain stopped"; exit 1 }

$gate = "UNKNOWN"
if (-not $SkipV) {
    $smoke = Join-Path $repo "results\NB-115V-smoke"
    if ((Step "v-smoke" @("scripts\run_nb115.py", "--stage", "V", "--epochs", "1", "--limit-train-batches", "20",
            "--limit-val-batches", "5", "--output", "`"$smoke`"")) -ne 0) { Note "V smoke failed; chain stopped"; exit 1 }
    Remove-Item -Recurse -Force $smoke
    if ((Step "v-train" @("scripts\run_nb115.py", "--stage", "V")) -eq 0) {
        $run = Latest (Join-Path $repo "results\NB-115V\2*\runs\*")
        if (((Step "v-average" @("scripts\average_checkpoints.py", "--run", "`"$run`"")) -eq 0) -and
            ((Lg "NB-115V" $run @("Xu2025Alljoined/13", "Xu2025Alljoined/20", "Xu2025Alljoined/11", "Xu2025Alljoined/5")) -eq 0) -and
            ((Step "v-gate" @("scripts\nb115_gate.py")) -eq 0)) {
            $gate = (Get-Content (Join-Path $out "v-gate.out.log") -Tail 1).Trim()
        }
    }
} elseif (Test-Path "results\LG-compare\HO-NB-115V\verdict.json") {
    $gate = (& $py -c "import json; print(json.load(open(r'results\LG-compare\HO-NB-115V\verdict.json'))['verdict'])").Trim()
}
Note "NB-115 gate: $gate"

if (-not $SkipE11b) {
    Step "e11b" @("scripts\final_ensembles.py", "--package") | Out-Null
}

$finals = @()
foreach ($seed in $Seeds) {
    if ((Get-Date).ToUniversalTime() -gt $cutoff) { Note "past cutoff; not starting NB-115F$seed"; break }
    if ((Step "f$seed-train" @("scripts\run_nb115.py", "--stage", "F", "--seed", "$seed")) -ne 0) { continue }
    $run = Latest (Join-Path $repo "results\NB-115F$seed\2*\runs\*")
    if ((Step "f$seed-average" @("scripts\average_checkpoints.py", "--run", "`"$run`"")) -ne 0) { continue }
    # Validation participants only (/13, /20): the F split trains on one of /11, /5. Used for the member's scale and a sanity score.
    if ((Lg "NB-115F$seed" $run @()) -ne 0) { continue }
    $finals += (Latest (Join-Path $repo "results\LG-NB-115F$seed\2*"))
    Note "final member ready: $($finals[-1])"
}

if ($gate -eq "PASS" -and $finals.Count -gt 0) {
    $label = "E11-plus-NB115F$($finals.Count)"
    $a = @("scripts\package_ensemble_submission.py", "--ensemble", "results\ENS-002\E11", "--label", $label,
        "--output", "submission\$label")
    foreach ($f in $finals) { $a += @("--extra-member", "`"$f`"") }
    if ((Step "package" $a) -eq 0) { Step "replay" @("scripts\replay_package_direct.py", "submission\$label.zip") | Out-Null }
} else {
    Note "no E11+NB-115F package (gate $gate, $($finals.Count) final members)"
}

$summary = @("gate: $gate", "final members: $($finals -join ', ')")
if (Test-Path "results\LG-compare\ENS-009\verdict.json") {
    $summary += "option 2: " + (& $py -c "import json; v=json.load(open(r'results\LG-compare\ENS-009\verdict.json')); print(v['winner'], {k: (x['qualifies'], x['invNR_diff'], x['top5_diff']) for k, x in v['verdicts'].items()})")
}
$summary += (Get-ChildItem "submission\*.zip" | Where-Object { $_.LastWriteTime -gt (Get-Date).AddDays(-1) } | ForEach-Object { "package: $($_.Name) $([math]::Round($_.Length / 1MB)) MB" })
$summary | Out-File -Encoding utf8 (Join-Path $out "summary.txt")
$summary | ForEach-Object { Note $_ }
Note "final-day chain done"
