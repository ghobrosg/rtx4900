"""Fine-tune a PRETRAINED AMT-S with an external flow (SEA-RAFT) mixed in after its coarsest decoder (RESEARCH_LOG.md sections 73 and 74, experiment E2b).

Same recipe as `finetune_amt.py` with the headline settings (Charbonnier + ternary + LPIPS-VGG x1 by step-0 calibration, AdamW, cosine learning rate to lr/10, 256 crops, batch 8, flips and time reversal, last.pth),
but the forward pass of AMT-S is replicated so that the flows from the middle frame to frame 0 and frame 1 predicted by AMT's coarsest decoder (1/8 grid, 1/8-pixel units) are mixed with the flows derived from SEA-RAFT (cached at 1/4
resolution by flow_cache_train_e74.py; middle-frame flows F_t0 = -0.25 F01 + 0.25 F10, F_t1 = 0.25 F01 - 0.25 F10) BEFORE the first correlation lookup: flow = (1 - lam) * AMT + lam * external. Per training sample lam = --lam with
probability --p_inject and 0 otherwise. Validation (500 held-out training triplets, full frames) reports PSNR with lam = --lam and with lam = 0; the checkpoint is selected by the lam = --lam PSNR. Test triplets are never used.
usage: python -I scripts/finetune_amt_flow.py --atd_root ../atd12k_data --amt_dir models/AMT --flows ../diag_e74/flows --val_flows ../diag_e73/flows --name AMT-S_flow --steps 30000 --lr 4e-5 --loss lpips --mult 1
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "diagnostics"))
from external_baselines import load_amt  # noqa: E402
from models.frame_interp.atd12k import Atd12k, split_atd  # noqa: E402
from models.frame_interp.metrics import psnr  # noqa: E402
from models.frame_interp.vimeo90k import augment  # noqa: E402


class Atd12kFlow(Dataset):
    """Frames from Atd12k plus the cached SEA-RAFT flows (1/4 resolution, upsampled to the frame size)."""

    def __init__(self, root, names, flows, split, train, crop=256, indices=None):
        self.base = Atd12k(root, names, False)
        self.flows, self.split, self.train, self.crop = flows, split, train, crop
        self.idx = indices if indices is not None else list(range(len(names)))

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        s = self.base[i]
        i0, gt, i1 = s["i0"], s["gt"], s["i1"]
        f = torch.from_numpy(np.load(os.path.join(self.flows, self.split, f"{self.idx[i]}.npy")).astype(np.float32))[None]
        f = F.interpolate(f, size=i0.shape[-2:], mode="bilinear", align_corners=False)[0]  # (4, H, W), full-resolution pixels
        f01, f10 = f[:2], f[2:]
        if self.train:
            i0, gt, i1, f01, f10 = augment(i0, gt, i1, f01, f10, (self.crop, self.crop))
        return dict(i0=i0, i1=i1, gt=gt, f01=f01, f10=f10)


def external_mid(f01, f10, hp, wp):
    """Middle-frame flows on the 1/8 grid of a (hp, wp) padded image, in 1/8-pixel units."""
    ft0 = -0.25 * f01 + 0.25 * f10
    ft1 = 0.25 * f01 - 0.25 * f10
    down = lambda x: F.adaptive_avg_pool2d(x, (hp // 8, wp // 8)) / 8.0
    return down(ft0), down(ft1)


def make_forward(model, amt_dir):
    sys.path.insert(0, amt_dir)
    from networks.blocks.multi_flow import multi_flow_combine
    from networks.blocks.raft import BidirCorrBlock, coords_grid

    def forward(img0, img1, emb, ext0, ext1, lam):
        """AMT-S forward at scale 1 (as networks/AMT-S.py, eval=True) with the external flow mixed in after the coarsest decoder; lam: (B,1,1,1)."""
        mean_ = torch.cat([img0, img1], 2).mean(1, keepdim=True).mean(2, keepdim=True).mean(3, keepdim=True)
        img0 = img0 - mean_
        img1 = img1 - mean_
        b, _, h, w = img0.shape
        coord = coords_grid(b, h // 8, w // 8, img0.device)
        fmap0, fmap1 = model.feat_encoder([img0, img1])
        corr_fn = BidirCorrBlock(fmap0, fmap1, radius=model.radius, num_levels=model.corr_levels)
        f0_1, f0_2, f0_3, f0_4 = model.encoder(img0)
        f1_1, f1_2, f1_3, f1_4 = model.encoder(img1)
        u0, u1, ft_3 = model.decoder4(f0_4, f1_4, emb)
        u0 = (1 - lam) * u0 + lam * ext0
        u1 = (1 - lam) * u1 + lam * ext1
        corr, fl = model._corr_scale_lookup(corr_fn, coord, u0, u1, emb, downsample=1)
        dft, dfl = model.update4(ft_3, fl, corr)
        d0, d1 = torch.chunk(dfl, 2, 1)
        u0, u1, ft_3 = u0 + d0, u1 + d1, ft_3 + dft
        u0, u1, ft_2 = model.decoder3(ft_3, f0_3, f1_3, u0, u1)
        corr, fl = model._corr_scale_lookup(corr_fn, coord, u0, u1, emb, downsample=2)
        dft, dfl = model.update3(ft_2, fl, corr)
        d0, d1 = torch.chunk(dfl, 2, 1)
        u0, u1, ft_2 = u0 + d0, u1 + d1, ft_2 + dft
        u0, u1, ft_1 = model.decoder2(ft_2, f0_2, f1_2, u0, u1)
        corr, fl = model._corr_scale_lookup(corr_fn, coord, u0, u1, emb, downsample=4)
        dft, dfl = model.update2(ft_1, fl, corr)
        d0, d1 = torch.chunk(dfl, 2, 1)
        u0, u1, ft_1 = u0 + d0, u1 + d1, ft_1 + dft
        u0, u1, mask, img_res = model.decoder1(ft_1, f0_1, f1_1, u0, u1)
        return torch.clamp(multi_flow_combine(model.comb_block, img0, img1, u0, u1, mask, img_res, mean_), 0, 1)

    return forward


@torch.no_grad()
def validate(fwd, model, va, dev, padder_cls, lam):
    model.eval()
    tot, n = 0.0, 0
    for b in va:
        i0, i1, gt, f01, f10 = (b[k].to(dev) for k in ("i0", "i1", "gt", "f01", "f10"))
        pad = padder_cls(i0.shape, 16)
        a0, a1 = pad.pad(i0, i1)
        f01p, f10p = pad.pad(f01, f10)
        e0, e1 = external_mid(f01p, f10p, a0.shape[-2], a0.shape[-1])
        emb = torch.full((len(gt), 1, 1, 1), 0.5, device=dev)
        pred = pad.unpad(fwd(a0, a1, emb, e0, e1, torch.full((len(gt), 1, 1, 1), lam, device=dev)))
        tot += psnr(pred, gt, reduce=False).sum().item()
        n += len(gt)
    model.train()
    return tot / n


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--atd_root", required=True)
    p.add_argument("--amt_dir", required=True)
    p.add_argument("--flows", required=True, help="training flows folder (contains train/<index>.npy)")
    p.add_argument("--val_flows", required=True, help="validation flows folder (contains val/<index>.npy)")
    p.add_argument("--name", required=True)
    p.add_argument("--out", default="runs")
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--crop", type=int, default=256)
    p.add_argument("--lr", type=float, default=4e-5)
    p.add_argument("--val_every", type=int, default=2000)
    p.add_argument("--n_val", type=int, default=500)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lam", type=float, default=0.5)
    p.add_argument("--p_inject", type=float, default=0.7)
    p.add_argument("--mult", type=float, default=1.0)
    a = p.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda")
    amt_dir = os.path.abspath(a.amt_dir)
    model = load_amt(amt_dir, "S", dev)
    fwd = make_forward(model, amt_dir)
    from losses.loss import CharbonnierLoss, TernaryLoss
    from utils.utils import InputPadder
    import lpips
    rec, ter = CharbonnierLoss(1.0, ["imgt_pred", "imgt"]), TernaryLoss(1.0, ["imgt_pred", "imgt"])
    vgg = lpips.LPIPS(net="vgg", verbose=False).to(dev).eval()
    tr_names, va_names = split_atd(a.atd_root, a.n_val)
    tr = DataLoader(Atd12kFlow(a.atd_root, tr_names, a.flows, "train", True, a.crop), a.bs, shuffle=True, num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0)
    va = DataLoader(Atd12kFlow(a.atd_root, va_names, a.val_flows, "val", False), 1, num_workers=min(a.workers, 4))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    run = os.path.join(a.out, a.name)
    os.makedirs(run, exist_ok=True)
    json.dump(dict(vars(a), kind="amt_finetune_flow"), open(os.path.join(run, "config.json"), "w"), indent=2)
    print(f"AMT-S + external flow fine-tune: {len(tr_names)} train / {len(va_names)} validation triplets", flush=True)
    emb = torch.full((a.bs, 1, 1, 1), 0.5, device=dev)

    def batch_forward(b, train):
        i0, i1, gt, f01, f10 = (b[k].to(dev, non_blocking=True) for k in ("i0", "i1", "gt", "f01", "f10"))
        e0, e1 = external_mid(f01, f10, i0.shape[-2], i0.shape[-1])
        lam = (torch.rand(len(gt), 1, 1, 1, device=dev) < a.p_inject).float() * a.lam if train else torch.full((len(gt), 1, 1, 1), a.lam, device=dev)
        return fwd(i0, i1, emb[: len(gt)], e0, e1, lam), gt

    v0 = validate(fwd, model, va, dev, InputPadder, 0.0)
    v1 = validate(fwd, model, va, dev, InputPadder, a.lam)
    print(f"step 0 val PSNR: lam 0 {v0:.3f} (zero-shot AMT-S), lam {a.lam} {v1:.3f}", flush=True)
    best, step = v1, 0
    torch.save(model.state_dict(), os.path.join(run, "best.pth")); torch.save(model.state_dict(), os.path.join(run, "last.pth"))
    model.eval()
    base_v, extra_v = [], []
    with torch.no_grad():
        for k, b in enumerate(tr):
            if k >= 32:
                break
            pr, gt = batch_forward(b, True)
            base_v.append((rec(imgt_pred=pr, imgt=gt) + ter(imgt_pred=pr, imgt=gt)).item())
            extra_v.append(vgg(pr * 2 - 1, gt * 2 - 1).mean().item())
    w_extra = a.mult * float(np.mean(base_v)) / float(np.mean(extra_v))
    print(f"calibration (zero-shot, 32 batches): mean base loss {np.mean(base_v):.4f}, mean lpips term {np.mean(extra_v):.4f} -> weight {w_extra:.4f} (mult {a.mult})", flush=True)
    model.train()
    t_last = time.time()
    while step < a.steps:
        for b in tr:
            pred, gt = batch_forward(b, True)
            loss = rec(imgt_pred=pred, imgt=gt) + ter(imgt_pred=pred, imgt=gt) + w_extra * vgg(pred * 2 - 1, gt * 2 - 1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            step += 1
            if step % 100 == 0:
                now = time.time()
                print(f"step {step} loss {loss.item():.4f} | {100 / (now - t_last):.2f} steps/s, peak GPU mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
                t_last = now
            if step % a.val_every == 0 or step == a.steps:
                v0 = validate(fwd, model, va, dev, InputPadder, 0.0)
                v1 = validate(fwd, model, va, dev, InputPadder, a.lam)
                print(f"step {step} val PSNR: lam 0 {v0:.3f}, lam {a.lam} {v1:.3f}", flush=True)
                torch.save(model.state_dict(), os.path.join(run, "last.pth"))
                if v1 > best:
                    best = v1
                    torch.save(model.state_dict(), os.path.join(run, "best.pth"))
            if step >= a.steps:
                break
    print(f"best val PSNR (lam {a.lam}) {best:.3f}", flush=True)


if __name__ == "__main__":
    main()
