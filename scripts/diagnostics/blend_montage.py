"""Visual seam check for the spatially adaptive scale (RESEARCH_LOG.md section 70, prediction d): for the test triplets where the blend beats / loses to scale 1 by the most, write
ground truth, scale 1, scale 0.5, blend and the mask in one montage. Pure inference.
usage: python -I scripts/diagnostics/blend_montage.py ATD12K_DATA --amt_dir models/AMT --ckpt runs/.../last.pth --npz ../diag_blend/scale_blend_gan003.npz --t0 4 --w 16 --out ../diag_blend/montage
"""
import argparse
import os
import sys

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from atd12k_check import load_rgb  # noqa: E402
from external_baselines import load_amt  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data")
    p.add_argument("--amt_dir", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--npz", required=True)
    p.add_argument("--t0", type=float, required=True)
    p.add_argument("--w", type=float, required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    dev = torch.device("cuda")
    amt_dir = os.path.abspath(a.amt_dir)
    model = load_amt(amt_dir, "S", dev)
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=True))
    model.eval()
    sys.path.insert(0, amt_dir)
    from utils.utils import InputPadder
    emb = torch.tensor(0.5).float().view(1, 1, 1, 1).to(dev)
    z = np.load(a.npz)
    names = z["tnames"]
    d = z["blend_psnr"] - z["s1_psnr"]
    pick = list(np.argsort(-d)[:3]) + list(np.argsort(d)[:2])
    os.makedirs(a.out, exist_ok=True)
    for i in pick:
        n = str(names[i])
        i0, gt, i1 = (load_rgb(os.path.join(a.data, "datasets", "test_2k_540p", n, f"frame{k}.png"))[None].to(dev) for k in (1, 2, 3))
        with torch.no_grad():
            p1 = InputPadder(i0.shape, 16)
            a0, a1 = p1.pad(i0, i1)
            o = model(a0, a1, emb, scale_factor=1.0, eval=False)
            pr1 = p1.unpad(o["imgt_pred"]).clamp(0, 1)
            mag = p1.unpad(o["flow0_pred"][0].norm(dim=2).mean(1)[:, None])[0, 0]
            p5 = InputPadder(i0.shape, 32)
            b0, b1 = p5.pad(i0, i1)
            pr5 = p5.unpad(model(b0, b1, emb, scale_factor=0.5, eval=True)["imgt_pred"]).clamp(0, 1)
        k = int(6 * 8) | 1
        mag = torch.from_numpy(cv2.GaussianBlur(mag.cpu().numpy(), (k, k), 8)).to(dev)
        m = ((mag - a.t0) / a.w).clamp(0, 1)[None, None]
        bl = (1 - m) * pr1 + m * pr5

        def im(t, lab):
            x = cv2.cvtColor((t[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR).copy()
            x = cv2.resize(x, (480, 270))
            cv2.putText(x, lab, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            return x

        mm = cv2.resize((m[0, 0].cpu().numpy() * 255).astype(np.uint8), (480, 270))
        mt = cv2.cvtColor(mm, cv2.COLOR_GRAY2BGR)
        cv2.putText(mt, "mask (white = half-size)", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        top = np.hstack([im(gt, "ground truth"), im(pr1, "scale 1"), im(pr5, "scale 0.5")])
        bot = np.hstack([im(bl, f"blend ({d[i]:+.2f} dB vs scale 1)"), mt, np.zeros_like(mt)])
        cv2.imwrite(os.path.join(a.out, f"{n}.jpg"), np.vstack([top, bot]), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print("wrote", n, f"{d[i]:+.2f}")


if __name__ == "__main__":
    main()
