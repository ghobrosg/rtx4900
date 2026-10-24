"""Gallery figure for the talk: ground truth, published AMT-S, our pipeline (perceptual-term fine-tune + motion-map blend) and the sharper mode (adversarial term + blend) on SEEDED RANDOM test triplets
(one per difficulty level, not cherry-picked) plus one clear win and the unsolved case. Pure inference; outside the git repository. Run with the project venv: rtx4900/.venv/Scripts/python.exe make_gallery.py"""
import json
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

DATA = os.path.join(ROOT, "atd12k_data")
OUT = os.path.join(HERE, "assets")
dev = torch.device("cuda")
model = load_amt(os.path.join(R, "models", "AMT"), "S", dev)
zs = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
sys.path.insert(0, os.path.join(R, "models", "AMT"))
from utils.utils import InputPadder  # noqa: E402

emb = torch.tensor(0.5).float().view(1, 1, 1, 1).to(dev)


def predict(i0, i1, t0=None, w=None):
    with torch.no_grad():
        p1 = InputPadder(i0.shape, 16)
        a0, a1 = p1.pad(i0, i1)
        o = model(a0, a1, emb, scale_factor=1.0, eval=(t0 is None))
        pr1 = p1.unpad(o["imgt_pred"]).clamp(0, 1)
        if t0 is None:
            return pr1
        mag = p1.unpad(o["flow0_pred"][0].norm(dim=2).mean(1)[:, None])[0, 0]
        p5 = InputPadder(i0.shape, 32)
        b0, b1 = p5.pad(i0, i1)
        pr5 = p5.unpad(model(b0, b1, emb, scale_factor=0.5, eval=True)["imgt_pred"]).clamp(0, 1)
    k = int(6 * 8) | 1
    mag = torch.from_numpy(cv2.GaussianBlur(mag.cpu().numpy(), (k, k), 8)).to(dev)
    m = ((mag - t0) / w).clamp(0, 1)[None, None]
    return (1 - m) * pr1 + m * pr5


names = sorted(os.listdir(os.path.join(DATA, "datasets", "test_2k_540p")))
lv = {n: json.load(open(os.path.join(DATA, "datasets", "test_2k_annotations", n, n + ".json")))["level"] for n in names}
rng = np.random.RandomState(5)
rand = [str(rng.choice([n for n in names if lv[n] == l])) for l in (0, 1, 2)]
rows = [(rand[0], "random, easy"), (rand[1], "random, medium"), (rand[2], "random, hard"), ("Japan_v2_2_118308_s3", "a clear win"), ("Disney_v4_20_044383_s2", "not solved")]
cols = {"published": zs, "ours": torch.load(os.path.join(R, "runs", "AMT-S_lpips_m1_lr4e-5_30k", "last.pth"), map_location="cpu", weights_only=True),
        "sharper": torch.load(os.path.join(R, "runs", "AMT-S_gan_a003", "last.pth"), map_location="cpu", weights_only=True)}
params = {"published": (None, None), "ours": (12.0, 8.0), "sharper": (4.0, 16.0)}
preds = {k: {} for k in cols}
gt, roi = {}, {}
for n, _ in rows:
    ann = json.load(open(os.path.join(DATA, "datasets", "test_2k_annotations", n, n + ".json")))["motion_RoI"]
    roi[n] = (ann["x"] / 2 + ann["width"] / 4, ann["y"] / 2 + ann["height"] / 4)
    gt[n] = load_rgb(os.path.join(DATA, "datasets", "test_2k_540p", n, "frame2.png")).permute(1, 2, 0).numpy()
for k, sd in cols.items():
    model.load_state_dict(sd)
    model.eval()
    for n, _ in rows:
        i0, i1 = (load_rgb(os.path.join(DATA, "datasets", "test_2k_540p", n, f"frame{j}.png"))[None].to(dev) for j in (1, 3))
        preds[k][n] = predict(i0, i1, *params[k])[0].permute(1, 2, 0).cpu().numpy()
CW, CH = 240, 135


def crop(img, cx, cy):
    x0 = int(min(max(cx - CW // 2, 0), img.shape[1] - CW))
    y0 = int(min(max(cy - CH // 2, 0), img.shape[0] - CH))
    return np.clip(img[y0:y0 + CH, x0:x0 + CW], 0, 1)


heads = ["real", "published", "ours", "sharper"]
fig, axs = plt.subplots(4, len(rows), figsize=(16.5, 7.6))
for c, (n, lab) in enumerate(rows):
    cx, cy = roi[n]
    for r, im in enumerate((gt[n], preds["published"][n], preds["ours"][n], preds["sharper"][n])):
        ax = axs[r, c]
        ax.imshow(cv2.resize(crop(im, cx, cy), (CW * 3, CH * 3), interpolation=cv2.INTER_CUBIC))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        if c == 0:
            ax.set_ylabel(heads[r], fontsize=17, color="#0B1F3A", rotation=90, labelpad=8)
    axs[0, c].set_title(lab, fontsize=20, color="#D64545" if lab == "not solved" else "#0B1F3A")
fig.tight_layout(h_pad=0.3, w_pad=0.3)
fig.savefig(os.path.join(OUT, "fig_gallery.png"), bbox_inches="tight", pad_inches=0.1)
print("gallery rows:", [n for n, _ in rows])
