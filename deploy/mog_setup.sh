#!/usr/bin/env bash
# Run ON the rented machine (in tmux session "mog"): environment and checkpoints for MoG-VFI (RESEARCH_LOG.md section 69). Python 3.10 instead of the README's 3.8.5 (3.8 is not installed; every pinned
# package supports 3.10), the one git dependency (microsoft/LoRA through a Tencent mirror) replaced by loralib from PyPI. Own virtual environment; the other environments are not touched.
set -uo pipefail
cd ~/csc490/MoG
uv venv --python 3.10 ../.venv_mog
source ../.venv_mog/bin/activate
uv pip install -q torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121
grep -v -E "^(git\+|torch|torchvision)" requirements.txt | grep -v "^$" > /tmp/mog_req.txt
echo loralib >> /tmp/mog_req.txt
uv pip install -q -r /tmp/mog_req.txt || echo "requirements install had errors"
uv pip install -q gdown
python -c "import torch, pytorch_lightning, xformers; print('mog env: torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'xformers', xformers.__version__)" || true
mkdir -p checkpoints emavfi/ckpt
python - <<'EOF'
from huggingface_hub import hf_hub_download
p = hf_hub_download("MCG-NJU/MoG", "ani.ckpt", local_dir="checkpoints")
print("downloaded", p)
EOF
gdown --folder "https://drive.google.com/drive/folders/16jUa3HkQ85Z5lb5gce1yoaWkP-rdCd0o" -O emavfi/ckpt 2>&1 | tail -5
ls -la checkpoints emavfi/ckpt
echo "MOG SETUP DONE $(date '+%F %T')"
