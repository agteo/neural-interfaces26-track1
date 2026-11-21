# One-off (2026-11-21): user asked to pause after NB-115V so track2/track3 can run short jobs.
# Waits for resume_v_then_final_day.ps1 to finish V (average, eval, gate), then stops the final_day_chain.ps1
# it hands over to, before option 2 / F members start. Restart later with:
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\final_day_chain.ps1 -SkipV
$repo = Split-Path -Parent $PSScriptRoot
$log = Join-Path $repo "results\chain-final-day\chain.log"
while (-not ((Get-Content $log -Tail 5) -match "handing over to final_day_chain")) { Start-Sleep 5 }
for ($i = 0; $i -lt 60; $i++) {
    $c = @(Get-CimInstance Win32_Process | Where-Object { $_.Name -match 'powershell' -and $_.CommandLine -match 'final_day_chain\.ps1' })
    if ($c.Count) { foreach ($p in $c) { & taskkill /T /F /PID $p.ProcessId | Out-Null }; break }
    Start-Sleep 2
}
"$((Get-Date).ToUniversalTime().ToString('s'))Z paused after V for other tracks (user request); resume with final_day_chain.ps1 -SkipV" |
    Out-File -Append -Encoding utf8 $log
