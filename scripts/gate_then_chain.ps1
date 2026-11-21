# Wait until the shared machine is free (no other agents' Python jobs, GPU idle, >= MinFreeMb available RAM
# for FreeMinutes consecutive one-minute checks), then run the screening chain.
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\gate_then_chain.ps1 -Id NB-114 -Launcher scripts\run_nb114.py
#   or any chain script with no arguments:  -Id final-day -ChainScript scripts\final_day_chain.ps1
param([Parameter(Mandatory)][string]$Id, [string]$Launcher = "", [string]$ChainScript = "", [string]$Resume = "",
      [int]$FreeMinutes = 15, [int]$MinFreeMb = 7000)
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$dir = Join-Path $repo "results\chain-$Id"
New-Item -ItemType Directory -Force $dir | Out-Null
$log = Join-Path $dir "gate.log"
function Note($m) { "$(Get-Date -Format s) $m" | Out-File -Append -Encoding utf8 $log }

$streak = 0
Note "gate start; need $FreeMinutes consecutive free minutes, >= $MinFreeMb MB available"
while ($streak -lt $FreeMinutes) {
    $others = @(Get-CimInstance Win32_Process | Where-Object {
        $_.Name -match '^python' -and $_.CommandLine -and $_.CommandLine -notmatch 'pyright' -and
        $_.CommandLine -notmatch 'neural-interfaces26-track1' })
    $gpu = (& nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits) -split ',\s*'
    $gpuMem = [int]$gpu[0]; $gpuUtil = [int]$gpu[1]
    $availMb = [int](Get-Counter '\Memory\Available MBytes').CounterSamples[0].CookedValue
    $free = ($others.Count -eq 0) -and ($gpuMem -lt 1000) -and ($gpuUtil -lt 10) -and ($availMb -ge $MinFreeMb)
    if ($free) { $streak++ } else { $streak = 0 }
    Note "others=$($others.Count) gpuMem=$gpuMem gpuUtil=$gpuUtil availMB=$availMb streak=$streak"
    if ($streak -lt $FreeMinutes) { Start-Sleep 60 }
}
Note "machine free; starting $Id chain"
if ($ChainScript) {
    $chainArgs = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", (Join-Path $repo $ChainScript))
} else {
    $chainArgs = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", (Join-Path $repo "scripts\run_screen_chain.ps1"), "-Id", $Id, "-Launcher", $Launcher)
    if ($Resume) { $chainArgs += @("-Resume", $Resume) }
}
& powershell @chainArgs
Note "$Id chain exit $LASTEXITCODE"
