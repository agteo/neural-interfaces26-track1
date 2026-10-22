$ErrorActionPreference = "Stop"

$ProjectDir = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectDir

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw "uv is required: https://docs.astral.sh/uv/getting-started/installation/"
}
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    throw "nvidia-smi was not found. Install or repair the NVIDIA driver first."
}

nvidia-smi
$env:UV_CACHE_DIR = Join-Path $ProjectDir ".uv-cache"
uv venv --python 3.12 .venv

# Let uv choose the CUDA wheel supported by the detected NVIDIA driver.
uv pip install --python .venv\Scripts\python.exe --torch-backend=auto torch torchvision torchaudio
uv pip install --python .venv\Scripts\python.exe -r requirements\core.txt

.venv\Scripts\python.exe scripts\check_environment.py --require-cuda

if (-not (Test-Path competition-kit\.git)) {
    git clone --depth 1 https://github.com/neural-interfaces26/2026-competition.git competition-kit
}

Write-Host "GPU setup complete. Activate it with: .venv\Scripts\Activate.ps1"
