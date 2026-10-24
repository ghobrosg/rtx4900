"""One clear case where the published model is obviously worse (Japan_v2_1_039313_s2: +15.7 dB over the published AMT-S with the headline fine-tune + motion-map blend): full frames and a zoom on the cloud.
Inference only. Run with the project venv: rtx4900/.venv/Scripts/python.exe make_clear_win.py"""
import os
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
R = os.path.join(ROOT, "rtx4900")
sys.path.insert(0, R)
sys.path.insert(0, os.path.join(R, "scripts", "diagnostics"))
from atd12k_check import load_rgb  # noqa: E402
from external_baselines import load_amt  # noqa: E402

N = "Japan_v2_1_039313_s2"
DATA = os.path.join(ROOT, "atd12k_data", "datasets", "test_2k_540p", N)
dev = torch.device("cuda")
model = load_amt(os.path.join(R, "models", "AMT"), "S", dev)
zs = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
ours_sd = torch.load(os.path.join(R, "runs", "AMT-S_lpips_m1_lr4e-5_30k", "last.pth"), map_location="cpu", weights_only=True)
sys.path.insert(0, os.path.join(R, "models", "AMT"))
from utils.utils import InputPadder  # noqa: E402

emb = torch.tensor(0.5).float().view(1, 1, 1, 1).to(dev)
i0, gt, i1 = (load_rgb(os.path.join(DATA, f"frame{k}.png"))[None].to(dev) for k in (1, 2, 3))


def predict(blend):
    with torch.no_grad():
        p1 = InputPadder(i0.shape, 16)
        a0, a1 = p1.pad(i0, i1)
        o = model(a0, a1, emb, scale_factor=1.0, eval=not blend)
        pr1 = p1.unpad(o["imgt_pred"]).clamp(0, 1)
        if not blend:
            return pr1
        mag = p1.unpad(o["flow0_pred"][0].norm(dim=2).mean(1)[:, None])[0, 0]
        p5 = InputPadder(i0.shape, 32)
        b0, b1 = p5.pad(i0, i1)
        pr5 = p5.unpad(model(b0, b1, emb, scale_factor=0.5, eval=True)["imgt_pred"]).clamp(0, 1)
    k = int(6 * 8) | 1
    mag = torch.from_numpy(cv2.GaussianBlur(mag.cpu().numpy(), (k, k), 8)).to(dev)
    m = ((mag - 12.0) / 8.0).clamp(0, 1)[None, None]
    return (1 - m) * pr1 + m * pr5


model.load_state_dict(zs)
model.eval()
pub = predict(False)
model.load_state_dict(ours_sd)
model.eval()
ours = predict(True)
to = lambda t: np.clip(t[0].permute(1, 2, 0).cpu().numpy(), 0, 1)
ims = {"real frame": to(gt), "published model": to(pub), "ours": to(ours)}
psnr = {k: float(10 * np.log10(1 / np.mean((v - to(gt)) ** 2))) for k, v in ims.items()}
H, W = ims["real frame"].shape[:2]
# zoom window around the cloud (x 300 to 780, y 0 to 270 of the 960x540 frame)
y0, y1, x0, x1 = 0, 270, 380, 860
fig, axs = plt.subplots(1, 3, figsize=(16, 4.4))
for ax, (k, im) in zip(axs, ims.items()):
    ax.imshow(im[y0:y1, x0:x1])
    ax.set_title(k + ("" if k == "real frame" else f"   ({psnr[k]:.1f} dB)"), fontsize=22, color="#D64545" if k == "published model" else "#0B1F3A")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "assets", "fig_clear_win.png"), bbox_inches="tight", pad_inches=0.1)
print({k: round(v, 2) for k, v in psnr.items()})
