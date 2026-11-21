# One-off (2026-11-21): after the post-V pause, let track2/track3 run, then resume the final-day chain (-SkipV).
#  1. wait for the "paused after V" line in chain.log (pause_after_v.ps1)
#  2. wait until the other agents are done: not before -NotBeforeUtc (default 08:00 UTC = 16:00 local), and the
#     machine free for -FreeMinutes consecutive minutes (no non-track1 Python, GPU idle, >= -MinFreeMb available)
#  3. run final_day_chain.ps1 -SkipV
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\final_day_resume_gated.ps1
param([string]$NotBeforeUtc = "2026-11-21T08:00:00Z", [int]$FreeMinutes = 15, [int]$MinFreeMb = 7000)
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$dir = Join-Path $repo "results\chain-final-day"
$chainLog = Join-Path $dir "chain.log"
$log = Join-Path $dir "resume_gate.log"
$notBefore = [DateTime]::Parse($NotBeforeUtc).ToUniversalTime()
function Note($m) { "$((Get-Date).ToUniversalTime().ToString('s'))Z $m" | Out-File -Append -Encoding utf8 $log }

Note "waiting for the post-V pause"
while (-not ((Get-Content $chainLog -Tail 5) -match "paused after V")) { Start-Sleep 30 }
Note "paused; watching other agents (start when free, not before $($notBefore.ToString('s'))Z)"
$seenOthers = $false; $streak = 0; $i = 0
while ($true) {
    $others = @(Get-CimInstance Win32_Process | Where-Object {
        $_.Name -match '^python' -and $_.CommandLine -and $_.CommandLine -notmatch 'pyright' -and
        $_.CommandLine -notmatch 'neural-interfaces26-track1' })
    $gpu = (& nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits) -split ',\s*'
    $availMb = [int](Get-Counter '\Memory\Available MBytes').CounterSamples[0].CookedValue
    if ($others.Count) { $seenOthers = $true }
    $free = ($others.Count -eq 0) -and ([int]$gpu[0] -lt 1000) -and ([int]$gpu[1] -lt 10) -and ($availMb -ge $MinFreeMb)
    if ($free) { $streak++ } else { $streak = 0 }
    # Not before -NotBeforeUtc (other agents may pause between short jobs; do not grab the machine in a gap).
    $allowed = (Get-Date).ToUniversalTime() -ge $notBefore
    if ($i % 10 -eq 0 -or -not $free) {
        $names = ($others | ForEach-Object { if ($_.CommandLine -match 'neural-interfaces26-(track\d)') { $Matches[1] } else { 'other' } } | Sort-Object -Unique) -join ','
        Note "others=$($others.Count) [$names] gpuMem=$($gpu[0]) gpuUtil=$($gpu[1]) availMB=$availMb seenOthers=$seenOthers streak=$streak"
    }
    $i++
    if ($allowed -and $streak -ge $FreeMinutes) { break }
    Start-Sleep 60
}
Note "machine free; starting final_day_chain.ps1 -SkipV"
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $repo "scripts\final_day_chain.ps1") -SkipV
Note "final_day_chain exit $LASTEXITCODE"
