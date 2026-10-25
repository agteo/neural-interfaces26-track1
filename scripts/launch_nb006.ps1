# Run manually from PowerShell. Artifacts/logs stay beside the repository.
$ErrorActionPreference = 'Stop'
$repoPath = Split-Path -Parent $PSScriptRoot
$runStamp = (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ')
$runPath = Join-Path (Split-Path -Parent $repoPath) "results\NB-006\$runStamp"
New-Item -ItemType Directory -Path $runPath | Out-Null
Write-Host "NB-006 artifacts: $runPath"
$pythonPath = Join-Path $repoPath '.venv\Scripts\python.exe'
$scriptPath = Join-Path $PSScriptRoot 'run_nb006.py'
# Python now logs directly; no native-stderr PowerShell pipeline.
& $pythonPath -u $scriptPath --output $runPath --retry
$runExitCode = $LASTEXITCODE
if ($runExitCode -ne 0) { throw "NB-006 exited with code $runExitCode. See $runPath\training.log" }
Write-Host "NB-006 finished. See $runPath\status.json and result.json"
