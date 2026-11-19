# Wait until the shared machine is free (no other agents' Python jobs, GPU idle, >= 8 GB RAM free for
# 15 consecutive one-minute checks), then resume the paused NB-113 chain from its last checkpoint.
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\gate_resume_nb113.ps1
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$log = Join-Path $repo "results\chain-NB-113\gate.log"
function Note($m) { "$(Get-Date -Format s) $m" | Out-File -Append -Encoding utf8 $log }
$ckpt = (Get-ChildItem (Join-Path $repo "results\NB-113\20261119T124205382168Z\runs\*\last.ckpt")).FullName
if (-not $ckpt) { Note "no last.ckpt; gate stopped"; exit 1 }

$need = 15
$streak = 0
Note "gate start; need $need consecutive free minutes; resume from $ckpt"
while ($streak -lt $need) {
    $others = @(Get-CimInstance Win32_Process | Where-Object {
        $_.Name -match '^python' -and $_.CommandLine -and $_.CommandLine -notmatch 'pyright' -and
        $_.CommandLine -notmatch 'neural-interfaces26-track1' })
    $gpu = (& nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits) -split ',\s*'
    $gpuMem = [int]$gpu[0]; $gpuUtil = [int]$gpu[1]
    $freeMb = [int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1024)
    $free = ($others.Count -eq 0) -and ($gpuMem -lt 1000) -and ($gpuUtil -lt 10) -and ($freeMb -ge 8000)
    if ($free) { $streak++ } else { $streak = 0 }
    Note "others=$($others.Count) gpuMem=$gpuMem gpuUtil=$gpuUtil freeMB=$freeMb streak=$streak"
    if ($streak -lt $need) { Start-Sleep 60 }
}
Note "machine free; resuming NB-113"
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $repo "scripts\run_screen_chain.ps1") -Id NB-113 -Launcher scripts\run_nb113.py -Resume $ckpt
Note "NB-113 chain exit $LASTEXITCODE"
