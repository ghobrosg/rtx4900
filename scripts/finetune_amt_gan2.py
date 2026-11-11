"""[Section 63 variant of finetune_amt_gan.py: adds --loss dists and --loss lpips_edge]
Fine-tune a PRETRAINED AMT model (Vimeo-trained, released weights) on ATD-12K animation triplets (RESEARCH_LOG.md section 30).

Nothing is trained from scratch: the released AMT-S/L/G weights are the starting point. Loss = AMT's own Charbonnier + Ternary reconstruction losses
(weights 1 and 1, as in AMT's config); AMT's flow loss is omitted because ATD-12K has no ground-truth flow. AdamW, cosine learning rate from --lr to
--lr/10, same crops / flips / time reversal as our other ATD-12K runs. Checkpoint selection by validation PSNR on 500 held-out training triplets
(full 540p frames, padded to a multiple of 16 as in AMT's demo); the step-0 model (= zero-shot AMT) is the first candidate. Test triplets are never used.
The third-party AMT code is imported from --amt_dir at run time (CC BY-NC 4.0, not part of this repository).

usage: python -I scripts/finetune_amt.py --atd_root ../atd12k_data --amt_dir ../external/AMT --size S --name AMT-S_atd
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
    p.add_argument("--loss", choices=["base", "edge", "lpips", "line", "dists", "lpips_edge"], default="base",
                   help="extra term on top of Charbonnier + ternary (section 43): Sobel-gradient L1, LPIPS(VGG), or line proximity")
    p.add_argument("--mult", type=float, default=1.0,
                   help="extra-term weight = mult * (mean base loss) / (mean extra term), both measured with the zero-shot model on 32 training batches at step 0")
    p.add_argument("--adv", type=float, default=0.0, help="weight of the generator's adversarial term (hinge loss, spectral-norm PatchGAN on RGB crops); 0 = off")
    p.add_argument("--d_lr", type=float, default=1e-4)
    p.add_argument("--wta", type=float, default=0.0, help="section 77: weight of a relaxed winner-takes-all Charbonnier loss over AMT's per-hypothesis candidate images (only the best of the K candidates per sample gets most of the gradient); 0 = off")
    p.add_argument("--wta_eps", type=float, default=0.05, help="share of the WTA loss spread over the non-winning candidates (relaxed WTA, Rupprecht et al. 2017)")
    p.add_argument("--stray_mult", type=float, default=0.0, help="weight multiplier of the stray-edge penalty (predicted edges far from target edges, models/frame_interp/line_loss.py), calibrated at step 0 like --mult; 0 = off")
    p.add_argument("--init", default="", help="checkpoint to start from instead of the published weights (loaded after the loss-weight calibration)")
    a = p.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda")
    amt_dir = os.path.abspath(a.amt_dir)
    model = load_amt(amt_dir, a.size, dev)
    from losses.loss import CharbonnierLoss, TernaryLoss  # AMT's own loss code
    from utils.utils import InputPadder
    rec, ter = CharbonnierLoss(1.0, ["imgt_pred", "imgt"]), TernaryLoss(1.0, ["imgt_pred", "imgt"])
    tr_names, va_names = split_atd(a.atd_root, a.n_val)
    tr = DataLoader(Atd12k(a.atd_root, tr_names, True, a.crop), a.bs, shuffle=True, num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0)
    va = DataLoader(Atd12k(a.atd_root, va_names, False), 1, num_workers=min(a.workers, 4))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    D = None
    if a.adv > 0:
        sn = torch.nn.utils.spectral_norm
        D = torch.nn.Sequential(sn(torch.nn.Conv2d(3, 64, 4, 2, 1)), torch.nn.LeakyReLU(0.2, True), sn(torch.nn.Conv2d(64, 128, 4, 2, 1)), torch.nn.LeakyReLU(0.2, True),
                                sn(torch.nn.Conv2d(128, 256, 4, 2, 1)), torch.nn.LeakyReLU(0.2, True), sn(torch.nn.Conv2d(256, 256, 3, 1, 1)), torch.nn.LeakyReLU(0.2, True),
                                sn(torch.nn.Conv2d(256, 1, 3, 1, 1))).to(dev)
        opt_d = torch.optim.Adam(D.parameters(), lr=a.d_lr, betas=(0.5, 0.999))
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
        elif a.loss == "dists":  # section 63: DISTS itself as the perceptual term (the evaluation then measures a trained-on metric, so DISTS is no longer independent)
            from DISTS_pytorch import DISTS
            dm = DISTS().to(dev).eval()
            extra = lambda p_, g_: dm(p_, g_, require_grad=True, batch_average=True)
        elif a.loss == "lpips_edge":  # section 63: LPIPS-VGG term plus the Sobel edge term, each calibrated to half of the multiplier
            import lpips
            vgg = lpips.LPIPS(net="vgg", verbose=False).to(dev).eval()
            extra = lambda p_, g_: 0.5 * vgg(p_ * 2 - 1, g_ * 2 - 1).mean() + 0.5 * edge_l1(p_, g_)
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
    stray_fn, w_stray = None, 0.0
    if a.stray_mult > 0:  # section 75, round 7: penalty on predicted edges far from every target edge, weight calibrated at step 0 like the other terms
        from models.frame_interp.line_loss import stray_penalty
        stray_fn = stray_penalty
        model.eval()
        base_s, stray_s = [], []
        with torch.no_grad():
            for k, b in enumerate(tr):
                if k >= 32:
                    break
                i0, i1, gt = (b[q].to(dev) for q in ("i0", "i1", "gt"))
                pr = model(i0, i1, emb, scale_factor=1.0, eval=True)["imgt_pred"]
                base_s.append((rec(imgt_pred=pr, imgt=gt) + ter(imgt_pred=pr, imgt=gt)).item())
                stray_s.append(stray_fn(pr, gt).item())
        w_stray = a.stray_mult * float(np.mean(base_s)) / float(np.mean(stray_s))
        print(f"stray calibration (zero-shot, 32 batches): mean base loss {np.mean(base_s):.4f}, mean stray term {np.mean(stray_s):.5f} -> weight {w_stray:.4f} (mult {a.stray_mult})", flush=True)
        cfg = json.load(open(os.path.join(run, "config.json")))
        cfg.update(stray_weight=w_stray, stray_term_mean=float(np.mean(stray_s)))
        json.dump(cfg, open(os.path.join(run, "config.json"), "w"), indent=2)
        model.train()
    if a.init:  # section 75: start from a fine-tuned checkpoint (loaded after the step-0 calibration, so the loss weights match the from-published runs)
        model.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=True))
        model.train()
    while step < a.steps:
        for b in tr:
            i0, i1, gt = (b[k].to(dev, non_blocking=True) for k in ("i0", "i1", "gt"))
            pred = model(i0, i1, emb, scale_factor=1.0, eval=True)["imgt_pred"]  # eval=True skips the flow outputs we have no labels for
            loss = rec(imgt_pred=pred, imgt=gt) + ter(imgt_pred=pred, imgt=gt)
            if extra is not None:
                loss = loss + w_extra * extra(pred, gt)
            if stray_fn is not None:
                loss = loss + w_stray * stray_fn(pred, gt)
            if a.wta > 0:  # section 77: relaxed winner-takes-all over the per-hypothesis candidates of multi_flow_combine
                import networks.blocks.multi_flow as mf
                cands = mf.LAST_WARPS.clamp(0, 1)
                e = torch.sqrt((cands - gt[:, None]) ** 2 + 1e-6).mean(dim=(2, 3, 4))  # [b, K] Charbonnier per sample and candidate
                k_ = e.shape[1]
                mn = e.min(1).values
                loss = loss + a.wta * ((1 - a.wta_eps) * mn + a.wta_eps * (e.sum(1) - mn) / (k_ - 1)).mean()
            if D is not None:
                loss = loss + a.adv * (-D(pred * 2 - 1).mean())  # generator side of the hinge loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            if D is not None:  # discriminator step: hinge loss, real = ground-truth middle frame, fake = the (detached) prediction
                d_loss = torch.relu(1 - D(gt * 2 - 1)).mean() + torch.relu(1 + D(pred.detach() * 2 - 1)).mean()
                opt_d.zero_grad(set_to_none=True)
                d_loss.backward()
                opt_d.step()
            step += 1
            if step % 100 == 0:
                now = time.time()
                print(f"step {step} loss {loss.item():.4f}" + (f" d_loss {d_loss.item():.3f}" if D is not None else "") + f" | {100 / (now - t_last):.2f} steps/s, peak GPU mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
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
