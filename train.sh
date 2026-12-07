#!/usr/bin/env bash
# One command: ./train.sh   (Linux or WSL; on Windows PowerShell use train.ps1)
# Sets up a virtualenv, installs PyTorch for your NVIDIA GPU, then trains for 4 hours.
# Extra flags pass through: ./train.sh --hours 2 --shard 3/8 --push-to-hub you/klocode-adapter
set -euo pipefail
cd "$(dirname "$0")"
command -v nvidia-smi >/dev/null || { echo "No NVIDIA GPU/driver found (nvidia-smi missing)."; exit 2; }
python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
pip install -q --upgrade pip
# CUDA 12.8 wheels cover RTX 50-series (Blackwell) as well as older cards.
pip install -q torch --index-url https://download.pytorch.org/whl/cu128
pip install -q -e ".[train]"
exec klocode-train "$@"
