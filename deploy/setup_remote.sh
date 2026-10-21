#!/usr/bin/env bash
# Run ON the rented machine after sync_up.sh has copied the project to ~/csc490.
set -euo pipefail
cd ~/csc490
python3 --version
python3 -m venv .venv
source .venv/bin/activate
pip install -q --upgrade pip
pip install -q torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -q -r rtx4900/deploy/requirements_remote.txt
python - <<'PY'
import torch
print("torch", torch.__version__, "cuda available:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
PY
mkdir -p logs
echo "setup ok"
