"""Where does the large-motion blur come from? (RESEARCH_LOG.md section 66). For a few hard triplets, run fine-tuned AMT-S models at several input scales
(scale_factor 1, 0.5, 0.25: the model sees the frames at that size, so the motion is that many times smaller) and write one montage per triplet:
ground truth, then one row per model, one column per scale, with PSNR. Pure inference; nothing is trained.

usage: python -I scripts/diagnostics/blur_sweep.py --amt_dir models/AMT --data ../atd12k_data --out ../diag_blur --models head=runs/A/last.pth,gan003=runs/B/last.pth --triplets NAME1,NAME2
"""
import argparse
import os
import sys

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from external_baselines import load_amt  # noqa: E402


def load_rgb(p):
    return torch.from_numpy(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--amt_dir", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--models", required=True, help="NAME=PATH,NAME=PATH (AMT-S fine-tuned state dicts)")
    p.add_argument("--triplets", required=True)
    p.add_argument("--scales", default="1.0,0.5,0.25")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda")
    model = load_amt(os.path.abspath(a.amt_dir), "S", dev)
    from utils.utils import InputPadder  # AMT's own package, importable after load_amt
    emb = torch.tensor(0.5).float().view(1, 1, 1, 1).to(dev)
    scales = [float(s) for s in a.scales.split(",")]
    cks = {k: v for k, v in (m.split("=") for m in a.models.split(","))}
    for name in a.triplets.split(","):
        base = os.path.join(a.data, "datasets", "test_2k_540p", name)
        i0, gt, i1 = (load_rgb(os.path.join(base, f"frame{k}.png"))[None].to(dev) for k in (1, 2, 3))
        tiles = [cv2.putText(cv2.cvtColor((gt[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR).copy(), "ground truth", (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)]
        rows = []
        for mname, path in cks.items():
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            model.eval()
            row = []
            for sc in scales:
                padder = InputPadder(i0.shape, int(round(16 / sc)))
                a0, a1 = padder.pad(i0, i1)
                with torch.no_grad():
                    pr = padder.unpad(model(a0, a1, emb, scale_factor=sc, eval=True)["imgt_pred"]).clamp(0, 1)
                psnr = float(10 * torch.log10(1 / ((pr - gt) ** 2).mean()))
                im = cv2.cvtColor((pr[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR).copy()
                cv2.putText(im, f"{mname} scale {sc}: {psnr:.2f} dB", (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                row.append(im)
                print(f"{name} {mname} scale {sc}: PSNR {psnr:.2f}", flush=True)
            rows.append(np.hstack(row))
        top = np.hstack([tiles[0]] + [np.zeros_like(tiles[0])] * (len(scales) - 1))
        cv2.imwrite(os.path.join(a.out, f"{name}.jpg"), np.vstack([top] + rows), [cv2.IMWRITE_JPEG_QUALITY, 90])


if __name__ == "__main__":
    main()
