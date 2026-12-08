"""[Variant 3: the window where BOTH the published model and the plain fine-tune miss lines that the perceptual-term fine-tune keeps]
Better line-detail figure for slide 8: among test triplets where the plain fine-tune loses the most line structure relative to the published model and the perceptual-term fine-tune keeps it (per-triplet edge F-score from diag_eval2),
find the window with the largest number of ground-truth edge pixels that the plain fine-tune misses (more than 2 px away) and the perceptual-term model has; show ground truth, published, plain fine-tune and ours at 5x.
Inference only. Used for the poster and the report (docs/report/fig/linecrops.png). Writes outside the repository (ATD-12K frames are copyrighted).
usage (project venv, from rtx4900/): .venv/Scripts/python.exe scripts/figures/make_line_zoom3.py"""
import csv
import os
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))  # CSC490/, the folder holding the repository and the data
R = os.path.join(ROOT, "rtx4900")
sys.path.insert(0, R)
sys.path.insert(0, os.path.join(R, "scripts", "diagnostics"))
from atd12k_check import load_rgb  # noqa: E402
from external_baselines import load_amt  # noqa: E402

DATA = os.path.join(ROOT, "atd12k_data")
rows = {r["triplet"]: r for r in csv.DictReader(open(os.path.join(R, "results", "diag_eval2", "eval_atd_S.csv")))}
g = lambda n, m, q: float(rows[n][f"{m}|{q}"])
cand = sorted(rows, key=lambda n: (g(n, "plain", "ef") + g(n, "published", "ef")) / 2 - g(n, "head_s0", "ef"))[:60]
cand = [n for n in cand if g(n, "published", "psnr") > 27 and g(n, "head_s0", "ef") > 0.5]  # moderate difficulty: the lines exist in all outputs
dev = torch.device("cuda")
model = load_amt(os.path.join(R, "models", "AMT"), "S", dev)
zs = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
sys.path.insert(0, os.path.join(R, "models", "AMT"))
from utils.utils import InputPadder  # noqa: E402

emb = torch.tensor(0.5).float().view(1, 1, 1, 1).to(dev)
sds = {"published": zs, "plain": torch.load(os.path.join(R, "runs", "AMT-S_atd", "last.pth"), map_location="cpu", weights_only=True),
       "ours": torch.load(os.path.join(R, "runs", "AMT-S_lpips_m1_lr4e-5_30k", "last.pth"), map_location="cpu", weights_only=True)}


def edges(img):
    g_ = cv2.cvtColor((np.clip(img, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    return cv2.Canny(g_, 100, 200) > 0


def missing(gt_e, pr_e):
    d = cv2.distanceTransform((~pr_e).astype(np.uint8), cv2.DIST_L2, 3)
    return gt_e & (d > 2)


best = None
preds = {}
for n in cand[:40]:
    i0, i1 = (load_rgb(os.path.join(DATA, "datasets", "test_2k_540p", n, f"frame{k}.png"))[None].to(dev) for k in (1, 3))
    gt = load_rgb(os.path.join(DATA, "datasets", "test_2k_540p", n, "frame2.png")).permute(1, 2, 0).numpy()
    out = {}
    for m, sd in sds.items():
        model.load_state_dict(sd)
        model.eval()
        p1 = InputPadder(i0.shape, 16)
        a0, a1 = p1.pad(i0, i1)
        with torch.no_grad():
            out[m] = p1.unpad(model(a0, a1, emb, scale_factor=1.0, eval=True)["imgt_pred"]).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
    ge, ep, eo, eu = edges(gt), edges(out["plain"]), edges(out["ours"]), edges(out["published"])
    mp, mo, mu = missing(ge, ep), missing(ge, eo), missing(ge, eu)
    score = 0.5 * (mp.astype(np.float32) + mu.astype(np.float32)) - mo.astype(np.float32) - 0.5 * np.abs(mp.astype(np.float32) - mu.astype(np.float32))  # missed by BOTH plain and published, kept by ours
    ker = np.ones((54, 96), np.float32)
    s = cv2.filter2D(score, -1, ker, anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)
    y, x = np.unravel_index(np.argmax(s[:gt.shape[0] - 54, :gt.shape[1] - 96]), (gt.shape[0] - 54, gt.shape[1] - 96))
    val = float(s[y, x])
    if best is None or val > best[0]:
        best = (val, n, int(y), int(x))
        preds = dict(out, gt=gt)
val, n, y, x = best
print("chosen", n, "window y,x", y, x, "score", val)
fig, axs = plt.subplots(1, 4, figsize=(15, 3.4))
for ax, (k, lab) in zip(axs, (("gt", "ground truth"), ("published", "published"), ("plain", "plain fine-tune"), ("ours", "fine-tune + perceptual term"))):
    ax.imshow(cv2.resize(np.clip(preds[k][y:y + 54, x:x + 96], 0, 1), (96 * 5, 54 * 5), interpolation=cv2.INTER_NEAREST))
    ax.set_title(lab, fontsize=20, color="#0B1F3A")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
fig.tight_layout()
os.makedirs(os.path.join(ROOT, "presentation", "assets"), exist_ok=True)
fig.savefig(os.path.join(ROOT, "presentation", "assets", "fig_line_zoom3.png"), bbox_inches="tight", pad_inches=0.1)
