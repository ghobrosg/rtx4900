"""Train AMT-S to read an inbetween sketch (RESEARCH_LOG.md section 82).

Start: AMT-S fine-tuned with 512 crops (seed 0, `runs/AMT-S_crop512/last.pth`), patched with a fourth input channel for the sketch in its context encoder
(zero initial weights: the patched model starts exactly as the crop-512 model; `models/frame_interp/sketch.py`). Training sketches are simulated from the
TRUE middle frame of each training crop with random roughness: with probability --p_none no sketch (all zeros, so the model keeps working without one),
otherwise displacement amplitude ~ U(0, --amp_max) px and a share ~ U(0, --drop_max) of the strokes deleted. Loss and schedule as the AMT fine-tunes:
Charbonnier + ternary + LPIPS-VGG x --mult (calibrated at step 0), AdamW, cosine from --lr to --lr/10. Checkpoint selection by validation PSNR on the 500
held-out training triplets WITH a rough sketch (amp 3, drop 0.3, seeded per triplet: the realistic case). Test triplets are never used.
usage: python -I scripts/finetune_amt_sketch.py --atd_root ../atd12k_data --amt_dir models/AMT --init runs/AMT-S_crop512/last.pth --name AMT-S_sketch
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
from torch.utils.data import DataLoader, Dataset

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from diagnostics.external_baselines import load_amt  # noqa: E402
from models.frame_interp.atd12k import Atd12k, split_atd  # noqa: E402
from models.frame_interp.metrics import psnr  # noqa: E402
from models.frame_interp.sketch import add_sketch_input, line_mask, roughen, sketch_tensor  # noqa: E402


class WithSketch(Dataset):
    """Wraps an Atd12k dataset; adds item["sk"] (1 x H x W) made from the item's own ground-truth middle frame."""
    def __init__(self, base, train, p_none=0.15, amp_max=4.0, drop_max=0.4, seed_offset=0):
        self.base, self.train, self.p_none, self.amp_max, self.drop_max, self.seed_offset = base, train, p_none, amp_max, drop_max, seed_offset

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        it = self.base[i]
        m = line_mask(it["gt"].permute(1, 2, 0).numpy())
        if self.train:
            rng = np.random.RandomState()
            if rng.rand() < self.p_none:
                it["sk"] = torch.zeros(1, *m.shape)
                return it
            m = roughen(m, rng, rng.uniform(0, self.amp_max), rng.uniform(0, self.drop_max))
        else:
            m = roughen(m, np.random.RandomState(self.seed_offset + i), 3.0, 0.3)
        it["sk"] = sketch_tensor(m)
        return it


@torch.no_grad()
def validate(model, enc, loader, dev, padder_cls):
    model.eval()
    tot, n = 0.0, 0
    emb = torch.full((1, 1, 1, 1), 0.5, device=dev)
    for b in loader:
        i0, i1, gt, sk = (b[k].to(dev) for k in ("i0", "i1", "gt", "sk"))
        pd = padder_cls(i0.shape, 16)
        a0, a1 = pd.pad(i0, i1)
        enc.sketch = pd.pad(sk)
        tot += psnr(pd.unpad(model(a0, a1, emb, scale_factor=1.0, eval=True)["imgt_pred"]).clamp(0, 1), gt, reduce=False).sum().item()
        n += len(gt)
    enc.sketch = None
    model.train()
    return tot / n


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--atd_root", required=True)
    p.add_argument("--amt_dir", required=True)
    p.add_argument("--init", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--out", default="runs")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--crop", type=int, default=384)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--val_every", type=int, default=2000)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mult", type=float, default=1.0)
    p.add_argument("--p_none", type=float, default=0.15)
    p.add_argument("--sketch_lr", type=float, default=1e-3, help="learning rate of the sketch path (version 2)")
    p.add_argument("--amp_max", type=float, default=4.0)
    p.add_argument("--drop_max", type=float, default=0.4)
    a = p.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda")
    amt_dir = os.path.abspath(a.amt_dir)
    model = load_amt(amt_dir, "S", dev)
    model.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=True))
    enc = add_sketch_input(model)
    model.to(dev)
    from losses.loss import CharbonnierLoss, TernaryLoss  # AMT's own loss code
    from utils.utils import InputPadder
    rec, ter = CharbonnierLoss(1.0, ["imgt_pred", "imgt"]), TernaryLoss(1.0, ["imgt_pred", "imgt"])
    tr_names, va_names = split_atd(a.atd_root, 500)
    tr = DataLoader(WithSketch(Atd12k(a.atd_root, tr_names, True, a.crop), True, a.p_none, a.amp_max, a.drop_max), a.bs, shuffle=True, num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0)
    va = DataLoader(WithSketch(Atd12k(a.atd_root, va_names, False), False, seed_offset=7000), 1, num_workers=4)
    sk_ids = {id(q) for q in enc.sketch_parameters()}
    opt = torch.optim.AdamW([{"params": [q for q in model.parameters() if id(q) not in sk_ids], "lr": a.lr},
                             {"params": enc.sketch_parameters(), "lr": a.sketch_lr}], weight_decay=0.0)  # section 82 amendment: the new sketch path learns faster
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    run = os.path.join(a.out, a.name)
    os.makedirs(run, exist_ok=True)
    json.dump(dict(vars(a), kind="amt_sketch"), open(os.path.join(run, "config.json"), "w"), indent=2)
    print(f"AMT-S sketch fine-tune: {len(tr_names)} train / {len(va_names)} validation triplets", flush=True)
    v = validate(model, enc, va, dev, InputPadder)
    print(f"step 0 val PSNR (rough sketch, zero-init sketch weights = crop-512 model) {v:.3f}", flush=True)
    best, step = v, 0
    torch.save(model.state_dict(), os.path.join(run, "best.pth")); torch.save(model.state_dict(), os.path.join(run, "last.pth"))
    import lpips
    vgg = lpips.LPIPS(net="vgg", verbose=False).to(dev).eval()
    extra = lambda p_, g_: vgg(p_ * 2 - 1, g_ * 2 - 1).mean()
    emb = torch.full((a.bs, 1, 1, 1), 0.5, device=dev)
    model.eval()
    base_v, extra_v = [], []
    with torch.no_grad():
        for k, b in enumerate(tr):
            if k >= 32:
                break
            i0, i1, gt, sk = (b[q].to(dev) for q in ("i0", "i1", "gt", "sk"))
            enc.sketch = sk
            pr = model(i0, i1, emb, scale_factor=1.0, eval=True)["imgt_pred"]
            base_v.append((rec(imgt_pred=pr, imgt=gt) + ter(imgt_pred=pr, imgt=gt)).item())
            extra_v.append(extra(pr, gt).item())
    w_extra = a.mult * float(np.mean(base_v)) / float(np.mean(extra_v))
    print(f"calibration (32 batches): mean base loss {np.mean(base_v):.4f}, mean lpips term {np.mean(extra_v):.4f} -> weight {w_extra:.4f} (mult {a.mult})", flush=True)
    model.train()
    t_last = time.time()
    while step < a.steps:
        for b in tr:
            i0, i1, gt, sk = (b[k].to(dev, non_blocking=True) for k in ("i0", "i1", "gt", "sk"))
            enc.sketch = sk
            pred = model(i0, i1, emb, scale_factor=1.0, eval=True)["imgt_pred"]
            loss = rec(imgt_pred=pred, imgt=gt) + ter(imgt_pred=pred, imgt=gt) + w_extra * extra(pred, gt)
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
                v = validate(model, enc, va, dev, InputPadder)
                print(f"step {step} val PSNR (rough sketch) {v:.3f} | sketch weight norm {sum(q.norm().item() ** 2 for q in enc.sketch_parameters()) ** 0.5:.4f}", flush=True)
                torch.save(model.state_dict(), os.path.join(run, "last.pth"))
                if v > best:
                    best = v
                    torch.save(model.state_dict(), os.path.join(run, "best.pth"))
            if step >= a.steps:
                break
    print(f"best val PSNR {best:.3f}")


if __name__ == "__main__":
    main()
