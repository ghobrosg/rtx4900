"""External baselines on ATD-12K (RESEARCH_LOG.md section 79): FILM (Reda et al., ECCV 2022; TorchScript port of the official weights, dajes/frame-interpolation-pytorch
v1.0.2, Apache-2.0) and RIFE 4.26 (Practical-RIFE, MIT; the author notes that 4.25+ improved anime scenes). Zero-shot, no tuning. Inference only.

Third-party files live outside the repository in `CSC490/external_dl/` (downloaded data, untrusted): FILM is loaded with torch.jit.load; RIFE's weights with
torch.load(weights_only=True) and its model code (`train_log/IFNet_HDv3.py`, read before use) with the `warp` helper re-implemented here (the standard
grid_sample backward warp of the RIFE repository) instead of downloading more code. Metrics, levels and hard slice as in the other evaluations; output .npz
files use the key `s1` so `scripts/analysis/compare_npz.py` can pair them with our models.
usage: python -I scripts/diagnostics/external_film_rife.py ATD12K_DATA --dl ../external_dl --models film,rife --out DIR
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from atd12k_check import chamfer, load_rgb  # noqa: E402
from external_baselines import edge_f  # noqa: E402
from models.frame_interp.metrics import psnr  # noqa: E402


def warp(inp, flow):
    b, _, h, w = flow.shape
    gh = torch.linspace(-1.0, 1.0, w, device=flow.device).view(1, 1, 1, w).expand(b, -1, h, -1)
    gv = torch.linspace(-1.0, 1.0, h, device=flow.device).view(1, 1, h, 1).expand(b, -1, -1, w)
    g = torch.cat([gh, gv], 1)
    f = torch.cat([flow[:, 0:1] / ((w - 1.0) / 2.0), flow[:, 1:2] / ((h - 1.0) / 2.0)], 1)
    return F.grid_sample(inp, (g + f).permute(0, 2, 3, 1), mode="bilinear", padding_mode="border", align_corners=True)


def load_rife(path, dev, ckpt=None, scale=1.0):
    src = open(os.path.join(path, "train_log", "IFNet_HDv3.py"), encoding="utf-8").read().replace("from model.warplayer import warp", "")
    ns = {"warp": warp}
    exec(compile(src, "IFNet_HDv3.py", "exec"), ns)  # read before use; plain nn.Module definitions
    net = ns["IFNet"]()
    if ckpt:  # section 80: a RIFE fine-tuned with scripts/finetune_rife.py (plain state dict)
        net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    else:
        sd = torch.load(os.path.join(path, "train_log", "flownet.pkl"), map_location="cpu", weights_only=True)
        net.load_state_dict({k.replace("module.", ""): v for k, v in sd.items() if k.startswith("module.")}, False)
    net.to(dev).eval()

    def run(i0, i1):
        h, w = i0.shape[-2:]
        ph, pw = ((h - 1) // 128 + 1) * 128, ((w - 1) // 128 + 1) * 128
        a0, a1 = (F.pad(x, (0, pw - w, 0, ph - h)) for x in (i0, i1))
        _, _, merged = net(torch.cat([a0, a1], 1), 0.5, [x / scale for x in (16, 8, 4, 2, 1)])
        return merged[-1][..., :h, :w]
    run.net = net  # section 86: access to the flows for the two-source uncertainty map
    return run


def load_film(path, dev):
    net = torch.jit.load(os.path.join(path, "film_net_fp32.pt"), map_location="cpu").to(dev).eval()

    def run(i0, i1):
        h, w = i0.shape[-2:]
        ph, pw = ((h - 1) // 64 + 1) * 64, ((w - 1) // 64 + 1) * 64
        pad = ((pw - w) // 2, pw - w - (pw - w) // 2, (ph - h) // 2, ph - h - (ph - h) // 2)
        a0, a1 = (F.pad(x, pad, mode="replicate") for x in (i0, i1))
        out = net(a0, a1, torch.full((1, 1), 0.5, device=dev))
        return out[..., pad[2]:pad[2] + h, pad[0]:pad[0] + w]
    return run


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("--dl", required=True)
    p.add_argument("--models", default="film,rife")
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--out", required=True)
    p.add_argument("--slice_csv", default="../overnight/final_atd12k/atd12k_per_triplet.csv")
    a = p.parse_args()
    import lpips
    dev = torch.device("cuda")
    lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    base = os.path.join(a.data, "datasets")
    allnames = sorted(os.listdir(os.path.join(base, "test_2k_540p")))
    sl = {r["triplet"]: float(r["B_atd_frozen|psnr"]) for r in csv.DictReader(open(a.slice_csv))}
    sc = np.array([sl[n] for n in allnames])
    hard = (sc <= np.sort(sc)[len(allnames) // 10 - 1])[: a.n]  # the hard slice is always defined on all 2,000 test triplets
    tnames = allnames[: a.n]
    levels = np.array([json.load(open(os.path.join(base, "test_2k_annotations", n, n + ".json")))["level"] for n in tnames])
    os.makedirs(a.out, exist_ok=True)
    loaders = {"film": lambda: load_film(os.path.join(a.dl, "film"), dev), "rife": lambda: load_rife(os.path.join(a.dl, "rife_v426"), dev)}
    for spec in a.models.split(","):  # 'film', 'rife', or NAME=CKPT@SCALE for a fine-tuned RIFE (section 80)
        if "=" in spec:
            name, rest = spec.split("=", 1)
            ck, sc_ = (rest.split("@") + ["1.0"])[:2]
            run = load_rife(os.path.join(a.dl, "rife_v426"), dev, ckpt=ck, scale=float(sc_))
        else:
            name = spec
            run = loaders[name]()
        R = {q: [] for q in ("psnr", "lpips", "cd", "ef")}
        with torch.no_grad():
            for n in tnames:
                i0, gt, i1 = (load_rgb(os.path.join(base, "test_2k_540p", n, f"frame{k}.png"))[None].to(dev) for k in (1, 2, 3))
                pr = run(i0, i1).clamp(0, 1)
                R["psnr"].append(psnr(pr, gt, reduce=False).item())
                R["lpips"].append(lp(pr * 2 - 1, gt * 2 - 1).item())
                R["cd"].append(chamfer(pr, gt))
                R["ef"].append(edge_f(pr, gt)[0])
        R = {q: np.array(v) for q, v in R.items()}
        print(f"{name:5s} PSNR {R['psnr'].mean():.3f} LPIPS {R['lpips'].mean():.4f} Chamfer {np.nanmean(R['cd']):.2f} EdgeF {R['ef'].mean():.3f} | L0 / L1 / L2 "
              + " / ".join(f"{R['psnr'][levels == l].mean():.2f}" for l in (0, 1, 2)) + f" | hard {R['psnr'][hard[: len(tnames)]].mean():.2f}", flush=True)
        np.savez(os.path.join(a.out, f"ext_{name}.npz"), tnames=np.array(tnames), levels=levels, hard=hard[: len(tnames)], **{f"s1_{q}": R[q] for q in R})


if __name__ == "__main__":
    main()
