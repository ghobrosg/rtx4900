#!/usr/bin/env bash
# Run ON the rented machine: environment and weights for ToonCrafter (Apache-2.0, https://github.com/ToonCrafter/ToonCrafter), separate from the AMT environment.
# Its requirements pin torch 2.0.0, numpy 1.24.2 and pytorch_lightning 1.9.3, so it gets its own Python 3.10 environment (CUDA 11.8 wheels run on the A100).
set -uo pipefail
cd ~/csc490/tooncrafter
export PATH=$HOME/.local/bin:$PATH
uv venv --python 3.10 ../.venv_toon
source ../.venv_toon/bin/activate
uv pip install -q torch==2.0.0 torchvision==0.15.1 --index-url https://download.pytorch.org/whl/cu118 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
grep -v -E "^(torch|torchvision|xformers|gradio|decord)" requirements.txt > /tmp/toon_req.txt
uv pip install -q -r /tmp/toon_req.txt || echo "requirements install had errors"
uv pip install -q xformers==0.0.18 --index-url https://download.pytorch.org/whl/cu118 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match || echo "xformers failed"
uv pip install -q decord || echo "decord failed"
python -c "import torch, pytorch_lightning; print('toon env: torch', torch.__version__, 'cuda', torch.cuda.is_available())" || true
# weights (10.5 GB) with the main environment's huggingface_hub
mkdir -p checkpoints/tooncrafter_512_interp_v1
~/csc490/.venv/bin/python - <<'PY'
from huggingface_hub import hf_hub_download
p = hf_hub_download("Doubiiu/ToonCrafter", "model.ckpt", local_dir="checkpoints/tooncrafter_512_interp_v1")
print("weights at", p)
PY
mv -n checkpoints/tooncrafter_512_interp_v1/model.ckpt checkpoints/tooncrafter_512_interp_v1/model.ckpt 2>/dev/null || true
ls -la checkpoints/tooncrafter_512_interp_v1
echo "toon env done"
