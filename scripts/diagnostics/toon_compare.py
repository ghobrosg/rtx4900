"""Compare ToonCrafter (zero-shot, 512x320) with AMT-S arms on the same ATD-12K test triplets and the same 512x320 region (RESEARCH_LOG.md section 52).

Inputs: the folder written by toon_baseline.py (per triplet: gt.png, pred7.png, pred8.png at 512x320 = ToonCrafter's resize of the short side to 320 plus centre crop of the 960x540 frames).
Each AMT arm predicts the middle frame at full resolution; the prediction goes through the SAME resize + centre crop before scoring, so every method is compared with the same ground-truth pixels.
Methods: frame average, AMT-S published, AMT-S fine-tuned (base loss), AMT-S fine-tuned + LPIPS term, ToonCrafter frame 7 and frame 8 (the two frames nearest the temporal middle; reported separately, no selection).
Metrics: PSNR, LPIPS (Alex), Chamfer, edge F-score. Reported per difficulty level (the sample is stratified, so there is no overall mean) with paired bootstrap CIs of every AMT arm against ToonCrafter frame 8.

usage: python -I scripts/diagnostics/toon_compare.py ATD12K_DATA TOON_OUT_DIR --amt_dir models/AMT [--arms NAME=ckpt,...]
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch
from torchvision import transforms

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from atd12k_check import chamfer, load_rgb  # noqa: E402
from external_baselines import edge_f, load_amt  # noqa: E402
from models.frame_interp.metrics import psnr  # noqa: E402


def png(path):
    return torch.from_numpy(cv2.cvtColor(cv2.imread(path)[..., :3], cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255.0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("toon")
    p.add_argument("--amt_dir", required=True)
    p.add_argument("--arms", default="AMT-S base ft=runs/AMT-S_atd/last.pth,AMT-S + LPIPS=runs/AMT-S_lpips_m1/last.pth")
    a = p.parse_args()
    import lpips
    dev = torch.device("cuda")
    base = os.path.join(a.data, "datasets")
    names = sorted(n for n in os.listdir(a.toon) if os.path.exists(os.path.join(a.toon, n, "pred8.png")))
    level = np.array([json.load(open(os.path.join(base, "test_2k_annotations", n, n + ".json")))["level"] for n in names])
    print(f"{len(names)} triplets finished (levels {dict(zip(*np.unique(level, return_counts=True)))})")
    amt_dir = os.path.abspath(a.amt_dir)
    model = load_amt(amt_dir, "S", dev)
    zs = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    arms = [("AMT-S published", None)] + [(s.rsplit("=", 1)[0], s.rsplit("=", 1)[1]) for s in a.arms.split(",") if s]
    sys.path.insert(0, amt_dir)
    from utils.utils import InputPadder
    lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    tf = transforms.Compose([transforms.Resize(320, antialias=True), transforms.CenterCrop((320, 512))])
    emb = torch.tensor(0.5).float().view(1, 1, 1, 1).to(dev)
    methods = ["Frame average"] + [n for n, _ in arms] + ["ToonCrafter frame 7", "ToonCrafter frame 8"]
    R = {m: {q: [] for q in ("psnr", "lpips", "cd", "ef")} for m in methods}
    preds = {m: [] for m in methods}
    for n in names:
        i0, i1 = (load_rgb(os.path.join(base, "test_2k_540p", n, f"frame{k}.png")) for k in (1, 3))
        preds["Frame average"].append(tf(0.5 * (i0 + i1)))
        preds["ToonCrafter frame 7"].append(png(os.path.join(a.toon, n, "pred7.png")))
        preds["ToonCrafter frame 8"].append(png(os.path.join(a.toon, n, "pred8.png")))
    for name, ck in arms:
        sd = zs if ck is None else torch.load(ck, map_location="cpu", weights_only=True)
        model.load_state_dict(sd)
        model.eval()
        for n in names:
            i0, i1 = (load_rgb(os.path.join(base, "test_2k_540p", n, f"frame{k}.png"))[None].to(dev) for k in (1, 3))
            padder = InputPadder(i0.shape, 16)
            a0, a1 = padder.pad(i0, i1)
            with torch.no_grad():
                pr = padder.unpad(model(a0, a1, emb, scale_factor=1.0, eval=True)["imgt_pred"]).clamp(0, 1)[0].cpu()
            preds[name].append(tf(pr))
    for m in methods:
        for k, n in enumerate(names):
            gt = png(os.path.join(a.toon, n, "gt.png"))[None].to(dev)
            pr = preds[m][k][None].to(dev)
            R[m]["psnr"].append(psnr(pr, gt, reduce=False).item())
            R[m]["lpips"].append(lp(pr * 2 - 1, gt * 2 - 1).item())
            R[m]["cd"].append(chamfer(pr, gt))
            R[m]["ef"].append(edge_f(pr, gt)[0])
    print(f"\n{'method':26s}" + "".join(f" | L{l} PSNR / LPIPS / Chamfer / EdgeF (n={int((level == l).sum())})" for l in (0, 1, 2)))
    for m in methods:
        cells = []
        for l in (0, 1, 2):
            k = level == l
            cells.append(f"{np.mean(np.array(R[m]['psnr'])[k]):5.2f} / {np.mean(np.array(R[m]['lpips'])[k]):.3f} / {np.nanmean(np.array(R[m]['cd'])[k]):5.2f} / {np.mean(np.array(R[m]['ef'])[k]):.3f}")
        print(f"{m:26s} | " + " | ".join(cells))
    rng = np.random.RandomState(0)

    def boot(d):
        d = d[~np.isnan(d)]
        m_ = [d[rng.randint(0, len(d), len(d))].mean() for _ in range(2000)]
        return np.percentile(m_, [2.5, 97.5])

    print("\npaired differences, AMT arm minus ToonCrafter frame 8 (95% bootstrap CI), per level:")
    for name, _ in arms:
        for l in (0, 1, 2):
            k = level == l
            if k.sum() < 5:
                continue
            out = []
            for q in ("psnr", "lpips", "ef"):
                d = (np.array(R[name][q]) - np.array(R["ToonCrafter frame 8"][q]))[k]
                lo, hi = boot(d)
                out.append(f"{q} {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
            print(f"  {name:24s} L{l}: " + " | ".join(out))
    with open(os.path.join(a.toon, "toon_compare_per_triplet.json"), "w") as f:
        json.dump(dict(names=names, level=level.tolist(), results={m: {q: [float(x) for x in v] for q, v in R[m].items()} for m in methods}), f)


if __name__ == "__main__":
    main()
