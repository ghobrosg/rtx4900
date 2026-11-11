"""Fine-tune the PRETRAINED RIFE 4.26 (Practical-RIFE, MIT) on ATD-12K with the recipe used for AMT (RESEARCH_LOG.md section 80).

Same data, crops, flips and time reversal, losses and schedule as `finetune_amt_gan2.py`: Charbonnier + ternary (AMT's own loss code, imported from --amt_dir),
optionally plus an LPIPS-VGG term whose weight is calibrated at step 0 (mult x mean base loss / mean LPIPS term on 32 training batches), AdamW, cosine learning
rate from --lr to --lr/10, checkpoint selection by validation PSNR on 500 held-out training triplets (full 540p frames, zero-padded to a multiple of 128 as in
RIFE's own inference code); the step-0 model (= zero-shot RIFE 4.26) is the first candidate. Test triplets are never used.
RIFE's model code and weights are third-party files in --rife_dir (outside the repository): the model code (`train_log/IFNet_HDv3.py`, read before use) is
executed with the `warp` helper re-implemented in `scripts/diagnostics/external_film_rife.py`; the weights load with weights_only=True.
usage: python -I scripts/finetune_rife.py --atd_root ../atd12k_data --amt_dir models/AMT --rife_dir ../external_dl/rife_v426 --name RIFE426_lpips --loss lpips --crop 512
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
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "diagnostics"))
from external_film_rife import warp  # noqa: E402
from models.frame_interp.atd12k import Atd12k, split_atd  # noqa: E402
from models.frame_interp.metrics import psnr  # noqa: E402

SCALES = [16, 8, 4, 2, 1]


def build_rife(rife_dir, ckpt=None):
    src = open(os.path.join(rife_dir, "train_log", "IFNet_HDv3.py"), encoding="utf-8").read().replace("from model.warplayer import warp", "")
    ns = {"warp": warp}
    exec(compile(src, "IFNet_HDv3.py", "exec"), ns)  # read before use; plain nn.Module definitions
    net = ns["IFNet"]()
    if ckpt:
        net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    else:
        sd = torch.load(os.path.join(rife_dir, "train_log", "flownet.pkl"), map_location="cpu", weights_only=True)
        net.load_state_dict({k.replace("module.", ""): v for k, v in sd.items() if k.startswith("module.")}, False)
    return net


def rife_forward(net, i0, i1, scale=1.0):
    """Middle frame for [B, 3, H, W] inputs in [0, 1]; zero-pads to a multiple of 128 (RIFE's inference code) and crops back."""
    h, w = i0.shape[-2:]
    ph, pw = ((h - 1) // 128 + 1) * 128, ((w - 1) // 128 + 1) * 128
    a0, a1 = (F.pad(x, (0, pw - w, 0, ph - h)) for x in (i0, i1))
    _, _, merged = net(torch.cat([a0, a1], 1), 0.5, [s / scale for s in SCALES])
    return merged[-1][..., :h, :w]


@torch.no_grad()
def validate(net, loader, dev):
    net.eval()
    tot, n = 0.0, 0
    for b in loader:
        i0, i1, gt = (b[k].to(dev) for k in ("i0", "i1", "gt"))
        tot += psnr(rife_forward(net, i0, i1).clamp(0, 1), gt, reduce=False).sum().item()
        n += len(gt)
    net.train()
    return tot / n


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--atd_root", required=True)
    p.add_argument("--amt_dir", required=True, help="only for AMT's Charbonnier and ternary loss code")
    p.add_argument("--rife_dir", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--out", default="runs")
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--crop", type=int, default=512)
    p.add_argument("--lr", type=float, default=4e-5)
    p.add_argument("--val_every", type=int, default=2000)
    p.add_argument("--n_val", type=int, default=500)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--loss", choices=["base", "lpips"], default="lpips")
    p.add_argument("--mult", type=float, default=1.0)
    a = p.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda")
    sys.path.insert(0, os.path.abspath(a.amt_dir))
    from losses.loss import CharbonnierLoss, TernaryLoss  # AMT's own loss code
    rec, ter = CharbonnierLoss(1.0, ["imgt_pred", "imgt"]), TernaryLoss(1.0, ["imgt_pred", "imgt"])
    net = build_rife(a.rife_dir).to(dev)
    tr_names, va_names = split_atd(a.atd_root, a.n_val)
    tr = DataLoader(Atd12k(a.atd_root, tr_names, True, a.crop), a.bs, shuffle=True, num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0)
    va = DataLoader(Atd12k(a.atd_root, va_names, False), 1, num_workers=min(a.workers, 4))
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    run = os.path.join(a.out, a.name)
    os.makedirs(run, exist_ok=True)
    json.dump(dict(vars(a), kind="rife_finetune"), open(os.path.join(run, "config.json"), "w"), indent=2)
    print(f"RIFE 4.26 fine-tune: {len(tr_names)} train / {len(va_names)} validation triplets", flush=True)
    v = validate(net, va, dev)
    print(f"step 0 val PSNR {v:.3f} (zero-shot RIFE 4.26)", flush=True)
    best, step = v, 0
    torch.save(net.state_dict(), os.path.join(run, "best.pth")); torch.save(net.state_dict(), os.path.join(run, "last.pth"))
    extra, w_extra = None, 0.0
    if a.loss == "lpips":
        import lpips
        vgg = lpips.LPIPS(net="vgg", verbose=False).to(dev).eval()
        extra = lambda p_, g_: vgg(p_ * 2 - 1, g_ * 2 - 1).mean()
        net.eval()
        base_v, extra_v = [], []
        with torch.no_grad():
            for k, b in enumerate(tr):
                if k >= 32:
                    break
                i0, i1, gt = (b[q].to(dev) for q in ("i0", "i1", "gt"))
                pr = rife_forward(net, i0, i1)
                base_v.append((rec(imgt_pred=pr, imgt=gt) + ter(imgt_pred=pr, imgt=gt)).item())
                extra_v.append(extra(pr, gt).item())
        w_extra = a.mult * float(np.mean(base_v)) / float(np.mean(extra_v))
        print(f"calibration (zero-shot, 32 batches): mean base loss {np.mean(base_v):.4f}, mean lpips term {np.mean(extra_v):.4f} -> weight {w_extra:.4f} (mult {a.mult})", flush=True)
        cfg = json.load(open(os.path.join(run, "config.json")))
        cfg.update(extra_weight=w_extra, base_loss_mean=float(np.mean(base_v)), extra_term_mean=float(np.mean(extra_v)))
        json.dump(cfg, open(os.path.join(run, "config.json"), "w"), indent=2)
    net.train()
    t_last = time.time()
    while step < a.steps:
        for b in tr:
            i0, i1, gt = (b[k].to(dev, non_blocking=True) for k in ("i0", "i1", "gt"))
            pred = rife_forward(net, i0, i1)
            loss = rec(imgt_pred=pred, imgt=gt) + ter(imgt_pred=pred, imgt=gt)
            if extra is not None:
                loss = loss + w_extra * extra(pred, gt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sched.step()
            step += 1
            if step % 100 == 0:
                now = time.time()
                print(f"step {step} loss {loss.item():.4f} | {100 / (now - t_last):.2f} steps/s, peak GPU mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
                t_last = now
            if step % a.val_every == 0 or step == a.steps:
                v = validate(net, va, dev)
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
