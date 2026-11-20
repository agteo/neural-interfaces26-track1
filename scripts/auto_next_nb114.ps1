# Overnight follow-up for NB-114 (user asleep; decided 2026-11-21):
#  1. wait for the NB-114 chain; if the RAM guard paused it, wait for >= 7 GB available for 10 minutes and resume
#     from last.ckpt (up to 3 times);
#  2. apply the pre-declared rule to HO-NB-114 (T200 invNR diff >= +0.002 with CI low > 0, full diff >= -0.002);
#  3. pass -> ENS-007: E11 (11 models) + NB-114 per-window ensemble, scored vs E11;
#     fail -> PR-001: learned residual prior on E11 predictions (MLP 1024 and linear), scored vs E11.
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\auto_next_nb114.ps1
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$py = Join-Path $repo ".venv\Scripts\python.exe"
$dir = Join-Path $repo "results\chain-NB-114"
$chainLog = Join-Path $dir "chain.log"
$log = Join-Path $dir "auto_next.log"
function Note($m) { "$(Get-Date -Format s) $m" | Out-File -Append -Encoding utf8 $log }
function Avail { [int](Get-Counter '\Memory\Available MBytes').CounterSamples[0].CookedValue }
function Step($name, [string[]]$arguments) {
    Note "$name start"
    $p = Start-Process -FilePath $py -ArgumentList $arguments -WorkingDirectory $repo -Wait -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $dir "$name.out.log") -RedirectStandardError (Join-Path $dir "$name.err.log")
    Note "$name exit $($p.ExitCode)"
    return $p.ExitCode
}

Note "auto start"
$resumes = 0
while ($true) {
    $last = if (Test-Path $chainLog) { Get-Content $chainLog -Tail 1 } else { "" }
    if ($last -match "chain done") { break }
    if ($last -match "failed") { Note "chain failed: $last; stopping"; exit 1 }
    if ($last -match "stopped by RAM guard") {
        if ($resumes -ge 3) { Note "paused 3 times; giving up"; exit 1 }
        Note "chain paused by RAM guard; waiting for >= 7000 MB available for 10 min"
        $ok = 0
        while ($ok -lt 10) { if ((Avail) -ge 7000) { $ok++ } else { $ok = 0 }; Start-Sleep 60 }
        $ckpt = (Get-ChildItem (Join-Path $repo "results\NB-114\*\runs\*\last.ckpt")).FullName
        $resumes++
        Note "resume $resumes from $ckpt"
        Start-Process powershell -ArgumentList "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "scripts\run_screen_chain.ps1",
            "-Id", "NB-114", "-Launcher", "scripts\run_nb114.py", "-Resume", "`"$ckpt`"" -WindowStyle Hidden | Out-Null
        Start-Sleep 5
        Start-Process powershell -ArgumentList "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "scripts\ram_guard.ps1",
            "-Id", "NB-114", "-MinMb", "500", "-Minutes", "5" -WindowStyle Hidden | Out-Null
        Start-Sleep 120
        continue
    }
    Start-Sleep 120
}
Note "NB-114 chain done"

$verdict = & $py -c @"
import json
p = json.load(open(r'results\LG-compare\HO-NB-114\heldout.json'))['pairs']['NB-114 - NB-079avg']
t, f = p['test_held_4rep_T200']['inv_norm_rank'], p['test_held_4rep']['inv_norm_rank']
ok = t['diff'] >= 0.002 and t['ci95'][0] > 0 and f['diff'] >= -0.002
print(('PASS' if ok else 'FAIL') + ' T200 %+.4f %s full %+.4f' % (t['diff'], t['ci95'], f['diff']))
"@
Note "rule: $verdict"

if ($verdict -match "^PASS") {
    $members = (& $py -c "import json; print('\n'.join(json.load(open(r'results\ENS-002\E11\ensemble.json'))['models']))") -split "`n" | Where-Object { $_.Trim() }
    $lg = (Get-ChildItem (Join-Path $repo "results\LG-NB-114\2*") -Directory | Sort-Object FullName | Select-Object -Last 1).FullName
    $ensArgs = @("scripts\ensemble_predictions.py", "--per-window", "--output", "results\ENS-007\E11n114")
    foreach ($m in $members) { $ensArgs += @("--model", $m.Trim()) }
    $ensArgs += @("--model", "`"$lg`"")
    if ((Step "ens007" $ensArgs) -ne 0) { exit 1 }
    Step "ens007-ho" @("scripts\lg_heldout.py", "--model", "E11=results\ENS-002\E11", "--model", "E11n114=results\ENS-007\E11n114",
        "--pair", "E11n114:E11", "--output", "results\LG-compare\ENS-007") | Out-Null
} else {
    if ((Step "pr001-mlp" @("scripts\prior_fit.py", "--source", "results\ENS-002\E11", "--output", "results\PR-001\mlp1024")) -eq 0) {
        Step "pr001-mlp-ho" @("scripts\lg_heldout.py", "--model", "E11=results\ENS-002\E11", "--model", "PR001mlp=results\PR-001\mlp1024",
            "--pair", "PR001mlp:E11", "--output", "results\LG-compare\PR-001-mlp") | Out-Null
    }
    if ((Step "pr001-lin" @("scripts\prior_fit.py", "--source", "results\ENS-002\E11", "--output", "results\PR-001\linear", "--hidden", "0")) -eq 0) {
        Step "pr001-lin-ho" @("scripts\lg_heldout.py", "--model", "E11=results\ENS-002\E11", "--model", "PR001lin=results\PR-001\linear",
            "--pair", "PR001lin:E11", "--output", "results\LG-compare\PR-001-lin") | Out-Null
    }
}
Note "auto done"
