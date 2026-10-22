"""[Section 53 variant of finetune_amt_hard.py: --freeze motion|rest freezes a module group]
[Section 50 variant of finetune_amt.py] Same recipe plus hard-case handling: --hard_mode oversample|weight (triplets whose endpoint-difference proxy is at least --hard_thr count as hard;
sampled --hard_factor times as often, or weighted --hard_factor times in the loss) and --sakuga_root (add Sakuga triplets with endpoint_diff >= --sakuga_min_diff, train split, minus the leak-flagged ones).

Fine-tune a PRETRAINED AMT model (Vimeo-trained, released weights) on ATD-12K animation triplets (RESEARCH_LOG.md section 30).

Nothing is trained from scratch: the released AMT-S/L/G weights are the starting point. Loss = AMT's own Charbonnier + Ternary reconstruction losses
(weights 1 and 1, as in AMT's config); AMT's flow loss is omitted because ATD-12K has no ground-truth flow. AdamW, cosine learning rate from --lr to
--lr/10, same crops / flips / time reversal as our other ATD-12K runs. Checkpoint selection by validation PSNR on 500 held-out training triplets
(full 540p frames, padded to a multiple of 16 as in AMT's demo); the step-0 model (= zero-shot AMT) is the first candidate. Test triplets are never used.
The third-party AMT code is imported from --amt_dir at run time (CC BY-NC 4.0, not part of this repository).

usage: python -I scripts/finetune_amt.py --atd_root ../atd12k_data --amt_dir ../external/AMT --size S --name AMT-S_atd
"""
import argparse
import csv
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from diagnostics.external_baselines import load_amt  # noqa: E402
from models.frame_interp.atd12k import Atd12k, split_atd  # noqa: E402
from models.frame_interp.metrics import psnr  # noqa: E402


@torch.no_grad()
def validate(model, loader, dev, padder_cls):
    model.eval()
    tot, n = 0.0, 0
    for b in loader:
        i0, i1, gt = (b[k].to(dev) for k in ("i0", "i1", "gt"))
        padder = padder_cls(i0.shape, 16)
        a0, a1 = padder.pad(i0, i1)
        pred = padder.unpad(model(a0, a1, torch.full((len(gt), 1, 1, 1), 0.5, device=dev), scale_factor=1.0, eval=True)["imgt_pred"]).clamp(0, 1)
        tot += psnr(pred, gt, reduce=False).sum().item()
        n += len(gt)
    model.train()
    return tot / n


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--atd_root", required=True)
    p.add_argument("--amt_dir", required=True)
    p.add_argument("--size", choices=["S", "L", "G"], default="S")
    p.add_argument("--name", required=True)
    p.add_argument("--out", default="runs")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--crop", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--val_every", type=int, default=2000)
    p.add_argument("--n_val", type=int, default=500)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--loss", choices=["base", "edge", "lpips", "line"], default="base",
                   help="extra term on top of Charbonnier + ternary (section 43): Sobel-gradient L1, LPIPS(VGG), or line proximity")
    p.add_argument("--mult", type=float, default=1.0,
                   help="extra-term weight = mult * (mean base loss) / (mean extra term), both measured with the zero-shot model on 32 training batches at step 0")
    p.add_argument("--hard_csv", default=None, help="CSV from scripts/difficulty_proxy.py (split,name,diff)")
    p.add_argument("--hard_thr", type=float, default=9.3, help="proxy value above which a triplet is hard (67th percentile of the ATD-12K training set)")
    p.add_argument("--hard_mode", choices=["none", "oversample", "weight"], default="none")
    p.add_argument("--hard_factor", type=float, default=3.0)
    p.add_argument("--sakuga_root", default=None, help="folder with triplets/ and manifest.csv (scripts/sakuga_build_triplets.py)")
    p.add_argument("--sakuga_min_diff", type=float, default=9.3)
    p.add_argument("--sakuga_leak", default=None, help="CSV of Sakuga triplet names to exclude (scripts/sakuga_leak_check.py)")
    p.add_argument("--freeze", choices=["none", "motion", "rest"], default="none",
                   help="freeze a module group (section 53): motion = feat_encoder, update2-4, decoder4 (correlation features, flow refinement, initial flow); "
                        "rest = encoder, decoder1-3, comb_block (context encoder, upsampling decoders with mask and residual, refinement)")
    a = p.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda")
    amt_dir = os.path.abspath(a.amt_dir)
    model = load_amt(amt_dir, a.size, dev)
    from losses.loss import CharbonnierLoss, TernaryLoss  # AMT's own loss code
    from utils.utils import InputPadder
    rec, ter = CharbonnierLoss(1.0, ["imgt_pred", "imgt"]), TernaryLoss(1.0, ["imgt_pred", "imgt"])
    tr_names, va_names = split_atd(a.atd_root, a.n_val)
    diffs = {n: float(d) for sp, n, d in csv.reader(open(a.hard_csv)) if sp == "train"} if a.hard_csv else {}
    flags = [1.0 if diffs.get(n, 0.0) >= a.hard_thr else 0.0 for n in tr_names]
    datasets = [Atd12k(a.atd_root, tr_names, True, a.crop, hard=flags)]
    n_sak = 0
    if a.sakuga_root:
        leak = {r[0] for r in csv.reader(open(a.sakuga_leak))} if a.sakuga_leak else set()
        sak = [r["triplet"] for r in csv.DictReader(open(os.path.join(a.sakuga_root, "manifest.csv")))
               if r["split"] == "train" and float(r["endpoint_diff"]) >= a.sakuga_min_diff and r["triplet"] not in leak]
        datasets.append(Atd12k(None, sak, True, a.crop, height=480, dir=os.path.join(a.sakuga_root, "triplets"), hard=[1.0] * len(sak)))
        flags += [1.0] * len(sak)
        n_sak = len(sak)
    ds = torch.utils.data.ConcatDataset(datasets)
    flags_t = torch.tensor(flags)
    if a.hard_mode == "oversample":
        sampler = torch.utils.data.WeightedRandomSampler(1.0 + (a.hard_factor - 1.0) * flags_t, num_samples=len(ds), replacement=True)
        tr = DataLoader(ds, a.bs, sampler=sampler, num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0)
    else:
        tr = DataLoader(ds, a.bs, shuffle=True, num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0)
    print(f"training set: {len(tr_names)} ATD-12K ({int(sum(flags[:len(tr_names)]))} hard) + {n_sak} Sakuga; hard_mode {a.hard_mode} x{a.hard_factor}", flush=True)
    va = DataLoader(Atd12k(a.atd_root, va_names, False), 1, num_workers=min(a.workers, 4))
    GROUPS = {"motion": ["feat_encoder", "update4", "update3", "update2", "decoder4"], "rest": ["encoder", "decoder3", "decoder2", "decoder1", "comb_block"]}
    if a.freeze != "none":
        for mod in GROUPS[a.freeze]:
            for q in getattr(model, mod).parameters():
                q.requires_grad_(False)
    n_tr, n_all = sum(q.numel() for q in model.parameters() if q.requires_grad), sum(q.numel() for q in model.parameters())
    print(f"trainable parameters: {n_tr} of {n_all} (freeze {a.freeze})", flush=True)
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    run = os.path.join(a.out, a.name)
    os.makedirs(run, exist_ok=True)
    json.dump(dict(vars(a), kind="amt_finetune"), open(os.path.join(run, "config.json"), "w"), indent=2)
    print(f"AMT-{a.size} fine-tune: {len(tr_names)} train / {len(va_names)} validation triplets", flush=True)

    v = validate(model, va, dev, InputPadder)
    print(f"step 0 val PSNR {v:.3f} (zero-shot AMT-{a.size})", flush=True)
    best, step = v, 0
    torch.save(model.state_dict(), os.path.join(run, "best.pth")); torch.save(model.state_dict(), os.path.join(run, "last.pth"))
    model.train()
    t_last = time.time()
    emb = torch.full((a.bs, 1, 1, 1), 0.5, device=dev)
    extra, w_extra = None, 0.0
    if a.loss != "base":
        from models.frame_interp.line_loss import edge_l1, line_proximity
        if a.loss == "lpips":
            import lpips
            vgg = lpips.LPIPS(net="vgg", verbose=False).to(dev).eval()  # VGG for training; the evaluation uses AlexNet, so the metric is not trained on directly
            extra = lambda p_, g_: vgg(p_ * 2 - 1, g_ * 2 - 1).mean()
        else:
            extra = edge_l1 if a.loss == "edge" else line_proximity
        model.eval()
        base_v, extra_v = [], []
        with torch.no_grad():
            for k, b in enumerate(tr):
                if k >= 32:
                    break
                i0, i1, gt = (b[q].to(dev) for q in ("i0", "i1", "gt"))
                pr = model(i0, i1, emb, scale_factor=1.0, eval=True)["imgt_pred"]
                base_v.append((rec(imgt_pred=pr, imgt=gt) + ter(imgt_pred=pr, imgt=gt)).item())
                extra_v.append(extra(pr, gt).item())
        w_extra = a.mult * float(np.mean(base_v)) / float(np.mean(extra_v))
        print(f"calibration (zero-shot, 32 batches): mean base loss {np.mean(base_v):.4f}, mean {a.loss} term {np.mean(extra_v):.4f} -> weight {w_extra:.4f} (mult {a.mult})", flush=True)
        cfg = json.load(open(os.path.join(run, "config.json")))
        cfg.update(extra_weight=w_extra, base_loss_mean=float(np.mean(base_v)), extra_term_mean=float(np.mean(extra_v)))
        json.dump(cfg, open(os.path.join(run, "config.json"), "w"), indent=2)
        model.train()
    while step < a.steps:
        for b in tr:
            i0, i1, gt = (b[k].to(dev, non_blocking=True) for k in ("i0", "i1", "gt"))
            pred = model(i0, i1, emb, scale_factor=1.0, eval=True)["imgt_pred"]  # eval=True skips the flow outputs we have no labels for
            if a.hard_mode == "weight":
                w_i = 1.0 + (a.hard_factor - 1.0) * b["hard"].to(dev)
                w_i = w_i / w_i.mean()
                li = torch.stack([rec(imgt_pred=pred[j:j + 1], imgt=gt[j:j + 1]) + ter(imgt_pred=pred[j:j + 1], imgt=gt[j:j + 1]) for j in range(len(pred))])
                if extra is not None:
                    li = li + w_extra * vgg(pred * 2 - 1, gt * 2 - 1).flatten()  # only the LPIPS extra term supports per-sample weights
                loss = (w_i * li).mean()
            else:
                loss = rec(imgt_pred=pred, imgt=gt) + ter(imgt_pred=pred, imgt=gt)
                if extra is not None:
                    loss = loss + w_extra * extra(pred, gt)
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
                v = validate(model, va, dev, InputPadder)
                print(f"step {step} val PSNR {v:.3f}", flush=True)
                torch.save(model.state_dict(), os.path.join(run, "last.pth"))
                if v > best:
                    best = v
                    torch.save(model.state_dict(), os.path.join(run, "best.pth"))
            if step >= a.steps:
                break
    print(f"best val PSNR {best:.3f}")


if __name__ == "__main__":
    main()
