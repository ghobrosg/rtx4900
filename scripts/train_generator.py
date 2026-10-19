"""Step 2-3: train Model A or B with L1 + Adam, select checkpoint by val PSNR."""
import argparse
import json
import os
import random
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))  # repo root, so `models.frame_interp` resolves
from models.frame_interp.vimeo90k import Vimeo, split_ids
from models.frame_interp.flow_aug import augment_flows
from models.frame_interp.inputs import IN_CH, build_input
from models.frame_interp.metrics import psnr
from models.frame_interp.unet import UNet


@torch.no_grad()
def validate(net, loader, mt, dev, flow_scale=1.0):
    net.eval()
    tot, n = 0.0, 0
    for b in loader:
        b = {k: v.to(dev) for k, v in b.items()}
        pred = net(build_input(mt, b["i0"], b["i1"], b["f01"], b["f10"], flow_scale))
        tot += psnr(pred, b["gt"]).item() * len(pred)
        n += len(pred)
    net.train()
    return tot / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["A", "B"], required=True)
    p.add_argument("--vimeo_root", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--out", default="runs")
    p.add_argument("--steps", type=int, default=100000)
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--val_every", type=int, default=2000)
    p.add_argument("--n_val", type=int, default=2000)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--flow_scale", type=float, default=1.0,
                   help="divide the flow channels fed to Model B by this (1.0 = original behaviour)")
    p.add_argument("--name", default=None, help="run directory name under --out (default: the model letter)")
    p.add_argument("--flow_aug", action="store_true",
                   help="Model B only: corrupt the flows during training (see models/frame_interp/flow_aug.py)")
    p.add_argument("--aug_p", type=float, default=0.5, help="probability that a sample's flows are corrupted")
    p.add_argument("--aug_sigma", type=float, default=3.0, help="max std (px) of the smooth-noise corruption")
    p.add_argument("--aug_patch", type=float, default=24.0, help="max length (px) of the patch-replacement vector")
    a = p.parse_args()
    if a.flow_aug and a.model != "B":
        p.error("--flow_aug only applies to Model B")

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr_ids, va_ids = split_ids(a.vimeo_root, a.n_val)
    tr = DataLoader(Vimeo(a.vimeo_root, a.cache, tr_ids, True), a.bs, shuffle=True,
                    num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0)
    va = DataLoader(Vimeo(a.vimeo_root, a.cache, va_ids, False), a.bs, num_workers=a.workers)

    net = UNet(IN_CH[a.model]).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    run = os.path.join(a.out, a.name or a.model)
    os.makedirs(run, exist_ok=True)
    with open(os.path.join(run, "config.json"), "w") as f:  # record exactly how this run was trained
        json.dump(vars(a), f, indent=2)
    print(f"model {a.model}: {sum(p.numel() for p in net.parameters())/1e6:.2f}M params, flow_scale {a.flow_scale}")

    # augmentation has its own generators, so enabling it does not change the training loader's shuffling
    aug_dev, aug_cpu = torch.Generator(device=dev).manual_seed(a.seed + 7), torch.Generator().manual_seed(a.seed + 7)
    step, best = 0, -1.0
    while step < a.steps:
        for b in tr:
            b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
            if a.flow_aug:
                b["f01"], b["f10"] = augment_flows(b["f01"], b["f10"], aug_dev, aug_cpu, a.aug_p, a.aug_sigma, a.aug_patch)
            pred = net(build_input(a.model, b["i0"], b["i1"], b["f01"], b["f10"], a.flow_scale))
            loss = (pred - b["gt"]).abs().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            if step % 100 == 0:
                print(f"step {step} L1 {loss.item():.4f}", flush=True)
            if step % a.val_every == 0 or step == a.steps:
                v = validate(net, va, a.model, dev, a.flow_scale)
                print(f"step {step} val PSNR {v:.3f}", flush=True)
                torch.save(net.state_dict(), os.path.join(run, "last.pth"))
                if v > best:
                    best = v
                    torch.save(net.state_dict(), os.path.join(run, "best.pth"))
            if step >= a.steps:
                break
    print(f"best val PSNR {best:.3f}")


if __name__ == "__main__":
    main()
