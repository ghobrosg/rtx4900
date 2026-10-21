"""Model C (proposal step 4): jointly fine-tune SEA-RAFT and the Model B generator on Vimeo-90K.

Vimeo-90K has no ground-truth flow, so SEA-RAFT's own supervised loss cannot be used. Instead the flow network is
trained through the interpolation task, with the gradient of the reconstruction loss flowing back through the
differentiable splatting into SEA-RAFT:

    loss = L1(generator(I0, I1, F01, F10, warps), I_1/2) + lam * mean|F - F_frozen|        (both directions)

where F_frozen comes from a frozen copy of the *initial* SEA-RAFT (the proposal's "weighted penalty on deviation from
frozen SEA-RAFT's flow predictions"). The generator starts from a trained Model B checkpoint.

--freeze_raft is the budget-matched control: the same generator, data, steps and learning rate, but SEA-RAFT stays
frozen (no penalty needed), i.e. "continue B for the same extra steps".

Outputs in <out>/<name>/: best.pth, last.pth (generator state_dicts, same format as train_generator.py),
raft_best.pth, raft_last.pth (SEA-RAFT state_dicts, loadable with load_searaft(ckpt=...)), config.json.
Checkpoint selection is by validation PSNR on the last --n_val train-list triplets with live flows (full frames).
Validation at step 0 records the starting point.
"""
import argparse
import copy
import json
import os
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))  # repo root, so `models.frame_interp` resolves
from models.frame_interp.atd12k import Atd12k, split_atd
from models.frame_interp.inputs import build_input
from models.frame_interp.metrics import psnr
from models.frame_interp.searaft import estimate_flow, load_searaft
from models.frame_interp.unet import UNet
from models.frame_interp.vimeo90k import Vimeo, split_ids

DEFAULT_HF = "MemorySlices/Tartan-C-T-TSKH432x960-M"
DEFAULT_CFG = "config/eval/sintel-M.json"


def load_generator_ckpt(path, dev):
    """Model B generator + the flow_scale it was trained with (from config.json next to it)."""
    sd = torch.load(path, map_location="cpu", weights_only=True)
    chs, i = [], 0
    while f"enc.{i}.0.weight" in sd:
        chs.append(sd[f"enc.{i}.0.weight"].shape[0])
        i += 1
    if sd["enc.0.0.weight"].shape[1] != 16:
        raise SystemExit(f"{path}: expected a Model B generator (16 input channels)")
    net = UNet(16, chs=tuple(chs))
    net.load_state_dict(sd)
    cfg = os.path.join(os.path.dirname(os.path.abspath(path)), "config.json")
    scale = float(json.load(open(cfg)).get("flow_scale", 1.0)) if os.path.exists(cfg) else 1.0
    return net.to(dev), scale


@torch.no_grad()
def validate(net, raft, ref, loader, dev, flow_scale):
    net.eval()
    raft.eval()
    tot = dev_px = 0.0
    n = 0
    for b in loader:
        i0, i1, gt = (b[k].to(dev) for k in ("i0", "i1", "gt"))
        f01, f10 = estimate_flow(raft, i0, i1), estimate_flow(raft, i1, i0)
        x = build_input("B", i0, i1, f01, f10, flow_scale)
        H, W = x.shape[-2:]
        x = torch.nn.functional.pad(x, (0, (-W) % 8, 0, (-H) % 8), mode="replicate")  # no-op when H and W are multiples of 8 (Vimeo); the U-Net pools 3 times
        pred = net(x)[..., :H, :W].clamp(0, 1)
        tot += psnr(pred, gt, reduce=False).sum().item()
        if ref is not None:
            dev_px += ((f01 - estimate_flow(ref, i0, i1)).norm(dim=1).mean((1, 2)) +
                       (f10 - estimate_flow(ref, i1, i0)).norm(dim=1).mean((1, 2))).sum().item() / 2
        n += len(gt)
    net.train()
    return tot / n, dev_px / n


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vimeo_root", default=None, help="required with --dataset vimeo")
    p.add_argument("--dataset", choices=["vimeo", "atd12k"], default="vimeo")
    p.add_argument("--atd_root", default=None, help="folder containing datasets/train_10k; required with --dataset atd12k")
    p.add_argument("--train_parts", choices=["all", "encoders", "heads"], default="all",
                   help="which SEA-RAFT parameters train: all; encoders (cnet, fnet, init_conv); heads (update_block, flow_head, upsample_weight)")
    p.add_argument("--init_gen", required=True, help="Model B generator checkpoint, e.g. runs/B_flow20_aug/best.pth")
    p.add_argument("--name", required=True, help="run directory name under --out")
    p.add_argument("--out", default="runs")
    p.add_argument("--raft_hf", default=DEFAULT_HF)
    p.add_argument("--raft_cfg", default=DEFAULT_CFG)
    p.add_argument("--raft_scale", type=int, default=1, help="SEA-RAFT input upsampling 2**scale")
    p.add_argument("--freeze_raft", action="store_true", help="control run: keep SEA-RAFT frozen")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--crop", type=int, default=256)
    p.add_argument("--lr_gen", type=float, default=1e-4)
    p.add_argument("--lr_raft", type=float, default=1e-5, help="one tenth of the generator rate (proposal)")
    p.add_argument("--wd_raft", type=float, default=1e-5)
    p.add_argument("--clip_raft", type=float, default=1.0, help="gradient-norm clip for SEA-RAFT (as in its own training)")
    p.add_argument("--lam", type=float, default=0.01, help="weight of the flow-deviation penalty (px, mean L1)")
    p.add_argument("--val_every", type=int, default=1000)
    p.add_argument("--n_val", type=int, default=2000)
    p.add_argument("--val_bs", type=int, default=8)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if (a.dataset == "vimeo" and not a.vimeo_root) or (a.dataset == "atd12k" and not a.atd_root):
        p.error(f"--dataset {a.dataset} needs {'--vimeo_root' if a.dataset == 'vimeo' else '--atd_root'}")
    if a.freeze_raft and a.train_parts != "all":
        p.error("--train_parts has no effect with --freeze_raft")

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda")
    net, flow_scale = load_generator_ckpt(a.init_gen, dev)
    raft = load_searaft(dev, cfg=a.raft_cfg, hf_id=a.raft_hf, scale=a.raft_scale, freeze=a.freeze_raft)
    raft.eval()  # BatchNorm statistics stay frozen (small batches); weights are still trained unless --freeze_raft
    if a.train_parts != "all":
        group = {"encoders": ("cnet", "fnet", "init_conv"), "heads": ("update_block", "flow_head", "upsample_weight")}[a.train_parts]
        for nm, prm in raft.named_parameters():
            prm.requires_grad_(nm.split(".")[0] in group)
        n_tr = sum(prm.numel() for prm in raft.parameters() if prm.requires_grad)
        print(f"training SEA-RAFT parts {group}: {n_tr / 1e6:.2f}M of {sum(prm.numel() for prm in raft.parameters()) / 1e6:.2f}M parameters", flush=True)
    ref = None
    if not a.freeze_raft:
        ref = copy.deepcopy(raft).eval().requires_grad_(False)
    if a.dataset == "vimeo":
        tr_ids, va_ids = split_ids(a.vimeo_root, a.n_val)
        tr_ds, va_ds, val_bs = (Vimeo(a.vimeo_root, None, tr_ids, True, crop=(a.crop, a.crop), flows=False),
                                Vimeo(a.vimeo_root, None, va_ids, False, flows=False), a.val_bs)
    else:  # ATD-12K: validation frames have different widths, so batch 1
        tr_names, va_names = split_atd(a.atd_root, a.n_val)
        tr_ds, va_ds, val_bs = Atd12k(a.atd_root, tr_names, True, a.crop), Atd12k(a.atd_root, va_names, False), 1
    tr = DataLoader(tr_ds, a.bs, shuffle=True, num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0)
    va = DataLoader(va_ds, val_bs, num_workers=min(a.workers, 4) if a.dataset == "atd12k" else a.workers)

    opt_g = torch.optim.Adam(net.parameters(), lr=a.lr_gen)
    opt_r = None if a.freeze_raft else torch.optim.AdamW([prm for prm in raft.parameters() if prm.requires_grad], lr=a.lr_raft, weight_decay=a.wd_raft)
    run = os.path.join(a.out, a.name)
    os.makedirs(run, exist_ok=True)
    with open(os.path.join(run, "config.json"), "w") as f:
        json.dump(dict(vars(a), flow_scale=flow_scale, model="B", kind="model_c"), f, indent=2)
    print(f"generator from {a.init_gen} (flow_scale {flow_scale}); SEA-RAFT {a.raft_hf} scale {a.raft_scale}, "
          f"{'FROZEN (control)' if a.freeze_raft else 'trainable, lr %g, lam %g' % (a.lr_raft, a.lam)}", flush=True)

    v, d = validate(net, raft, ref, va, dev, flow_scale)
    print(f"step 0 val PSNR {v:.3f}  mean flow deviation from initial {d:.3f} px", flush=True)
    best, step = v, 0

    def save(tag):
        torch.save(net.state_dict(), os.path.join(run, f"{tag}.pth"))
        torch.save(raft.state_dict(), os.path.join(run, f"raft_{tag}.pth"))

    save("best"); save("last")  # step-0 state is the first "best"; any trained checkpoint must beat it
    net.train()
    t_last = time.time()
    while step < a.steps:
        for b in tr:
            i0, i1, gt = (b[k].to(dev, non_blocking=True) for k in ("i0", "i1", "gt"))
            with torch.set_grad_enabled(not a.freeze_raft):
                f01, f10 = estimate_flow(raft, i0, i1), estimate_flow(raft, i1, i0)
            pred = net(build_input("B", i0, i1, f01, f10, flow_scale))
            rec = (pred - gt).abs().mean()
            loss, pen = rec, torch.zeros((), device=dev)
            if ref is not None:
                with torch.no_grad():
                    r01, r10 = estimate_flow(ref, i0, i1), estimate_flow(ref, i1, i0)
                pen = ((f01 - r01).abs().mean() + (f10 - r10).abs().mean()) / 2
                loss = rec + a.lam * pen
            opt_g.zero_grad(set_to_none=True)
            if opt_r is not None:
                opt_r.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(raft.parameters(), a.clip_raft) if opt_r is not None else torch.zeros(())
            opt_g.step()
            if opt_r is not None:
                opt_r.step()
            step += 1
            if step % 100 == 0:
                now = time.time()
                print(f"step {step} L1 {rec.item():.4f} flow-dev {pen.item():.3f} px raft-grad-norm {float(gnorm):.2f} "
                      f"| {100 / (now - t_last):.2f} steps/s, peak GPU mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
                t_last = now
            if step % a.val_every == 0 or step == a.steps:
                v, d = validate(net, raft, ref, va, dev, flow_scale)
                print(f"step {step} val PSNR {v:.3f}  mean flow deviation from initial {d:.3f} px", flush=True)
                save("last")
                if v > best:
                    best = v
                    save("best")
            if step >= a.steps:
                break
    print(f"best val PSNR {best:.3f}")


if __name__ == "__main__":
    main()
