# Queue: wait for the NB-112 chain to finish, extract DINOv2 depth-0.4 targets, then run the NB-113 screening chain.
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\queue_nb113.ps1
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$py = Join-Path $repo ".venv\Scripts\python.exe"
$log = Join-Path $repo "results\targets\queue-nb113.log"
function Note($m) { "$(Get-Date -Format s) $m" | Out-File -Append -Encoding utf8 $log }

$chain112 = Join-Path $repo "results\chain-NB-112\chain.log"
Note "waiting for NB-112 chain"
while (-not ((Test-Path $chain112) -and (Select-String -Path $chain112 -Pattern "chain done|failed|stopped" -Quiet))) { Start-Sleep 60 }
Note "NB-112 chain finished"

$target = Join-Path $repo "results\targets\dinov2-layer0.4.npz"
if (-not (Test-Path $target)) {
    $env:PYTHONUTF8 = "1"
    Note "extract layer 0.4 start"
    $p = Start-Process -FilePath $py -ArgumentList "scripts\extract_targets.py", "--layers", "0.4", "--output", "`"$target`"" `
        -WorkingDirectory $repo -Wait -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $repo "results\targets\layer04.out.log") -RedirectStandardError (Join-Path $repo "results\targets\layer04.err.log")
    Note "extract layer 0.4 exit $($p.ExitCode)"
    if ($p.ExitCode -ne 0 -or -not (Test-Path $target)) { Note "extraction failed; queue stopped"; exit 1 }
}
Note "NB-113 chain start"
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $repo "scripts\run_screen_chain.ps1") -Id NB-113 -Launcher scripts\run_nb113.py
Note "NB-113 chain exit $LASTEXITCODE"
