#!/usr/bin/env bash
# Run ON the rented machine after sync_up.sh has copied the project to ~/csc490.
# The image ships Python 3.11, but our pinned packages (numpy 2.5.x, scipy 1.18, pandas 3.0) need Python >= 3.12, so uv installs a standalone Python 3.12.
set -euo pipefail
cd ~/csc490
python3 --version
pip install -q uv
uv venv --python 3.12 .venv
source .venv/bin/activate
python --version
uv pip install -q torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
uv pip install -q -r rtx4900/deploy/requirements_remote.txt
python - <<'PY'
import torch
print("torch", torch.__version__, "cuda available:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
PY
mkdir -p logs
echo "setup ok"
