# One command (Windows PowerShell):  .\train.ps1
# Extra flags pass through: .\train.ps1 --hours 2 --shard 3/8
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { Write-Error "No NVIDIA GPU/driver found."; exit 2 }
python -m venv .venv
& .\.venv\Scripts\Activate.ps1
python -m pip install -q --upgrade pip
pip install -q torch --index-url https://download.pytorch.org/whl/cu128
pip install -q -e ".[train]"
klocode-train @args
