# Pause a track1 chain if the shared machine runs low on RAM: when available memory stays below MinMb for
# Minutes consecutive one-minute checks, stop the chain and its Python processes (resume later with
# run_screen_chain.ps1 -Resume <last.ckpt>). Exits by itself when the chain log says done/failed/stopped.
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\ram_guard.ps1 -Id NB-114
param([Parameter(Mandatory)][string]$Id, [int]$MinMb = 1000, [int]$Minutes = 3)
$repo = Split-Path -Parent $PSScriptRoot
$chainLog = Join-Path $repo "results\chain-$Id\chain.log"
$log = Join-Path $repo "results\chain-$Id\ram_guard.log"
function Note($m) { "$(Get-Date -Format s) $m" | Out-File -Append -Encoding utf8 $log }
Note "guard start; pause if available < $MinMb MB for $Minutes min"
$low = 0
while ($true) {
    if ((Test-Path $chainLog) -and ((Get-Content $chainLog -Tail 1) -match "chain done|failed|stopped")) { Note "chain ended; guard exit"; exit 0 }
    $avail = [int](Get-Counter '\Memory\Available MBytes').CounterSamples[0].CookedValue
    if ($avail -lt $MinMb) { $low++; Note "low RAM: $avail MB ($low/$Minutes)" } else { $low = 0 }
    if ($low -ge $Minutes) {
        # Only this chain's own process tree (never other agents' jobs).
        $chains = Get-CimInstance Win32_Process | Where-Object {
            $_.Name -match 'powershell' -and $_.CommandLine -match "run_screen_chain\.ps1.*$Id" }
        foreach ($c in $chains) { & taskkill /T /F /PID $c.ProcessId | Out-Null; Note "stopped chain tree $($c.ProcessId)" }
        "$(Get-Date -Format s) stopped by RAM guard (available $avail MB)" | Out-File -Append -Encoding utf8 $chainLog
        exit 0
    }
    Start-Sleep 60
}
