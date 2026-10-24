"""Candidates where the published model is obviously worse than ours: test triplets with the largest PSNR gain of (headline fine-tune + motion-map blend) over the published AMT-S; renders ground truth, published and ours for the top ones.
Inference only. Run with the project venv: rtx4900/.venv/Scripts/python.exe make_obvious.py [N]"""
import csv
import os
import sys

import cv2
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
N = int(sys.argv[1]) if len(sys.argv) > 1 else 10
z = np.load(os.path.join(ROOT, "diag_blend", "scale_blend_head.npz"))
names, bl = list(z["tnames"]), z["blend_psnr"]
pub = {r["triplet"]: float(r["published|psnr"]) for r in csv.DictReader(open(os.path.join(ROOT, "diag_eval3", "eval_atd_S.csv")))}
gain = np.array([bl[i] - pub[str(names[i])] for i in range(len(names))])
order = [i for i in np.argsort(-gain) if str(names[i]) != "Japan_v2_2_118308_s3"][:N]
dev = torch.device("cuda")
model = load_amt(os.path.join(R, "models", "AMT"), "S", dev)
zs = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
ours_sd = torch.load(os.path.join(R, "runs", "AMT-S_lpips_m1_lr4e-5_30k", "last.pth"), map_location="cpu", weights_only=True)
sys.path.insert(0, os.path.join(R, "models", "AMT"))
from utils.utils import InputPadder  # noqa: E402

emb = torch.tensor(0.5).float().view(1, 1, 1, 1).to(dev)


def predict(i0, i1, blend):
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


def img(t):
    return cv2.cvtColor((t[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)


rows = []
for i in order:
    n = str(names[i])
    i0, gt, i1 = (load_rgb(os.path.join(DATA, "datasets", "test_2k_540p", n, f"frame{k}.png"))[None].to(dev) for k in (1, 2, 3))
    model.load_state_dict(zs)
    model.eval()
    pp = predict(i0, i1, False)
    model.load_state_dict(ours_sd)
    model.eval()
    po = predict(i0, i1, True)
    tiles = []
    for lab, t in (("real", gt), ("published", pp), ("ours", po)):
        x = cv2.resize(img(t), (400, 225))
        cv2.putText(x, lab, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        tiles.append(x)
    cv2.putText(tiles[0], f"{n} +{gain[i]:.1f} dB", (6, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    rows.append(np.hstack(tiles))
    print(n, f"{gain[i]:+.1f} dB")
half = (len(rows) + 1) // 2
col1 = np.vstack(rows[:half])
col2 = np.vstack(rows[half:] + [np.zeros_like(rows[0])] * (half - len(rows[half:])))
cv2.imwrite(os.path.join(HERE, "_obvious_candidates.jpg"), np.hstack([col1, col2]), [cv2.IMWRITE_JPEG_QUALITY, 90])
