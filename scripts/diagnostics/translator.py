"""Sketch translator T (RESEARCH_LOG.md section 91). Runs in the project venv.

T maps (hand sketch, Anime2Sketch of AMT's output, AMT's output) at the 512x320 crop to an Anime2Sketch-style sketch of the middle frame, which
ToonCrafter then receives through toon_sketch.py's hand-sketch path, unchanged. T0 (--no_hand) is the same network without the hand channel.
Training pairs come from translator_data.py (train mode); the hand-sketch channel is a synthetic tracing made from the target (synth_hand).

  python -I scripts/diagnostics/translator.py preview --data ../diag_e94/train --out ../diag_e94/synth_preview.png
  python -I scripts/diagnostics/translator.py train   --data ../diag_e94/train --out ../diag_e94/T [--no_hand]
  python -I scripts/diagnostics/translator.py apply   --test ../diag_e94/test_hand.npz --names ../diag_e94/names_drawn.json --hand_dir ../../human_sketch/drawn
                                                      --T ../diag_e94/T/best.pth --T0 ../diag_e94/T0/best.pth --out ../diag_e94/sketches
  python -I scripts/diagnostics/translator.py synth   --test ../diag_e94/test2_hard.npz --names N.json --T ../diag_e94/T/best.pth --out ../diag_e94/sketches_syn
"""
import argparse
import json
import math
import os
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))


def skeleton(b):
    """Morphological skeleton of a 0/1 uint8 mask (same construction as the hand_thin arm of toon_sketch.py)."""
    sk, img = np.zeros_like(b), b.copy()
    while img.any():
        er = cv2.erode(img, CROSS)
        sk |= img & (1 - cv2.dilate(er, CROSS))
        img = er
    return sk


def synth_hand(a2s, rng):
    """A tracing-like sketch from an Anime2Sketch sketch (uint8 HxW, 255 = white): keep the main strokes, drop small details and some whole strokes,
    displace slightly, redraw black at 2-4 px. Returns float HxW in [0, 1] (1 = white), like the traced drawings."""
    H, W = a2s.shape
    line = (a2s < rng.uniform(150, 200)).astype(np.uint8)  # Anime2Sketch draws grey strokes: a high threshold keeps them
    filled = cv2.morphologyEx(line, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))  # solid dark masses (hair, shadows, bars)
    outline = filled - cv2.erode(filled, CROSS)  # a tracer draws their outline, not their inside
    thin = line & (1 - cv2.dilate(filled, CROSS))
    n, lab, st, _ = cv2.connectedComponentsWithStats(thin, connectivity=8)
    keep = np.zeros(n, np.uint8); keep[1:] = st[1:, cv2.CC_STAT_AREA] >= rng.uniform(20, 80)
    sk = skeleton(keep[lab]) | outline
    n, lab, st, _ = cv2.connectedComponentsWithStats(sk, connectivity=8)
    drop = rng.uniform(0.1, 0.5)  # a tracer skips small details, not the long outlines that carry the shape
    keep = ((rng.uniform(size=n) >= drop) | (st[:, cv2.CC_STAT_AREA] >= 60)).astype(np.uint8); keep[0] = 0
    sk = keep[lab]
    amp = rng.uniform(0, 3)
    gh, gw = 6, 10
    dx = cv2.resize(rng.normal(0, amp, (gh, gw)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    dy = cv2.resize(rng.normal(0, amp, (gh, gw)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    xx, yy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    sk = cv2.remap(sk * 255, xx + dx, yy + dy, cv2.INTER_LINEAR) > 64
    w = int(rng.choice([2, 3, 4]))
    ink = cv2.dilate(sk.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (w, w)))
    return cv2.GaussianBlur(1.0 - ink.astype(np.float32), (0, 0), 0.5)


class Block(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU(), nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU())

    def forward(self, x):
        return self.f(x)


class UNet(nn.Module):
    def __init__(self, cin, ch=(32, 64, 128, 256)):
        super().__init__()
        self.down = nn.ModuleList()
        c = cin
        for o in ch:
            self.down.append(Block(c, o)); c = o
        self.up = nn.ModuleList([Block(ch[i + 1] + ch[i], ch[i]) for i in reversed(range(len(ch) - 1))])
        self.head = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, b in enumerate(self.down):
            x = b(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        for b, s in zip(self.up, reversed(skips[:-1])):
            x = b(torch.cat([F.interpolate(x, size=s.shape[2:], mode="bilinear", align_corners=False), s], 1))
        return torch.sigmoid(self.head(x))


def make_input(hand, a2s_amt, amt, no_hand):
    """hand, a2s_amt: B x H x W in [0,1]; amt: B x H x W x 3 in [0,1] -> B x C x H x W."""
    parts = ([] if no_hand else [hand[:, None]]) + [a2s_amt[:, None], amt.permute(0, 3, 1, 2)]
    return torch.cat(parts, 1) * 2 - 1


class Pairs(torch.utils.data.Dataset):
    def __init__(self, folder, idx, train, seed=0):
        self.folder, self.idx, self.train, self.seed = folder, idx, train, seed
        self.mm = None

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        if self.mm is None:  # opened lazily so every DataLoader worker has its own memmap
            self.mm = {n: np.load(os.path.join(self.folder, f"{n}.npy"), mmap_mode="r") for n in ("amt", "a2s_amt", "a2s_gt")}
        i = self.idx[k]
        rng = np.random.default_rng(None if self.train else self.seed + i)
        gt, aa, am = self.mm["a2s_gt"][i], self.mm["a2s_amt"][i], self.mm["amt"][i]
        if self.train:
            y, x = rng.integers(0, 320 - 256 + 1), rng.integers(0, 512 - 256 + 1)
            gt, aa, am = gt[y:y + 256, x:x + 256], aa[y:y + 256, x:x + 256], am[y:y + 256, x:x + 256]
            if rng.uniform() < 0.5:
                gt, aa, am = gt[:, ::-1], aa[:, ::-1], am[:, ::-1]
        gt, aa, am = (np.ascontiguousarray(v) for v in (gt, aa, am))
        hand = synth_hand(gt, rng)
        f = lambda v: torch.from_numpy(v.astype(np.float32) / 255.0)
        return torch.from_numpy(hand), f(aa), f(am), f(gt)


def loss_fn(pred, gt):
    w = 1.0 + 4.0 * (gt < 0.5).float()
    return (w * (pred - gt).abs()).mean()


def train(a):
    names = json.load(open(os.path.join(a.data, "names.json")))
    val = set(json.load(open(os.path.join(a.data, "val.json"))))
    tr_idx = [i for i, n in enumerate(names) if n not in val]
    va_idx = [i for i, n in enumerate(names) if n in val]
    torch.manual_seed(a.seed)
    dev = torch.device("cuda")
    net = UNet(4 if a.no_hand else 5).to(dev)
    print(f"{sum(p.numel() for p in net.parameters()) / 1e6:.2f} M parameters; train {len(tr_idx)}, val {len(va_idx)}; no_hand={a.no_hand}", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    dl = torch.utils.data.DataLoader(Pairs(a.data, tr_idx, True), batch_size=a.bs, shuffle=True, num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0)
    vl = torch.utils.data.DataLoader(Pairs(a.data, va_idx, False, seed=12345), batch_size=8, shuffle=False, num_workers=a.workers)
    os.makedirs(a.out, exist_ok=True)
    best, step, t0, run = float("inf"), 0, time.time(), []
    while step < a.steps:
        for hand, aa, am, gt in dl:
            hand, aa, am, gt = (v.to(dev, non_blocking=True) for v in (hand, aa, am, gt))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = net(make_input(hand, aa, am, a.no_hand))
            loss = loss_fn(pred.float()[:, 0], gt)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            run.append(loss.item()); step += 1
            if step % a.val_every == 0 or step == a.steps:
                net.eval(); vs = []
                with torch.no_grad():
                    for h2, a2, m2, g2 in vl:
                        h2, a2, m2, g2 = (v.to(dev) for v in (h2, a2, m2, g2))
                        vs.append(loss_fn(net(make_input(h2, a2, m2, a.no_hand))[:, 0], g2).item())
                net.train()
                v = float(np.mean(vs))
                if v < best:
                    best = v; torch.save(net.state_dict(), os.path.join(a.out, "best.pth"))
                print(f"step {step} train {np.mean(run):.4f} val {v:.4f} (best {best:.4f}) {(time.time() - t0) / 60:.1f} min", flush=True)
                run = []
            if step >= a.steps:
                break
    torch.save(net.state_dict(), os.path.join(a.out, "last.pth"))
    # reference: the same validation loss for the no-network baselines (a2s of AMT's output; an all-white sketch)
    bl = {"a2s_amt": [], "white": []}
    for h2, a2, m2, g2 in vl:
        bl["a2s_amt"].append(loss_fn(a2, g2).item()); bl["white"].append(loss_fn(torch.ones_like(g2), g2).item())  # same shapes (a 4-D vs 3-D comparison broadcast across the batch in the first run)
    print("val reference (same loss): " + ", ".join(f"{k} {np.mean(v):.4f}" for k, v in bl.items()), flush=True)


def load_net(path, no_hand, dev):
    net = UNet(4 if no_hand else 5).to(dev)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.eval()


def run_T(net, hand, aa, am, no_hand, dev):
    t = lambda v: torch.from_numpy(np.ascontiguousarray(v).astype(np.float32))[None].to(dev)
    with torch.no_grad():
        return net(make_input(t(hand), t(aa / 255.0), t(am / 255.0), no_hand))[0, 0].cpu().numpy()


def save_sketch(folder, n, sk):  # same file name and format as the traced drawings, so toon_sketch.py's hand path reads it unchanged
    os.makedirs(folder, exist_ok=True)
    cv2.imwrite(os.path.join(folder, f"{n}_trace.png"), (np.clip(sk, 0, 1) * 255 + 0.5).astype(np.uint8))


def apply(a):
    dev = torch.device("cuda")
    T, T0 = load_net(a.T, False, dev), load_net(a.T0, True, dev)
    d = np.load(a.test)
    names = json.load(open(a.names))
    for n in names:
        hand = cv2.imread(os.path.join(a.hand_dir, f"{n}_trace.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        am, aa, ag = d[f"amt_{n}"], d[f"a2s_amt_{n}"].astype(np.float32), d[f"a2s_gt_{n}"]
        save_sketch(os.path.join(a.out, "tr"), n, run_T(T, hand, aa, am, False, dev))
        save_sketch(os.path.join(a.out, "tr0"), n, run_T(T0, hand, aa, am, True, dev))
        save_sketch(os.path.join(a.out, "amt_a2s"), n, aa / 255.0)
        save_sketch(os.path.join(a.out, "a2s_crop"), n, ag / 255.0)
    print("sketches in", a.out, "for", len(names), "triplets")


def synth(a):  # secondary test: synthetic tracings of test triplets (seed per triplet index), raw and translated
    dev = torch.device("cuda")
    T = load_net(a.T, False, dev)
    d = np.load(a.test)
    names = json.load(open(a.names))
    for i, n in enumerate(names):
        hand = synth_hand(d[f"a2s_gt_{n}"], np.random.default_rng(910000 + i))
        save_sketch(os.path.join(a.out, "syn_raw"), n, hand)
        save_sketch(os.path.join(a.out, "syn_tr"), n, run_T(T, hand, d[f"a2s_amt_{n}"].astype(np.float32), d[f"amt_{n}"], False, dev))
    print("synthetic sketches in", a.out, "for", len(names), "triplets")


def preview(a):  # synthetic tracings of a few TRAINING triplets, next to their targets (for setting the synthesis by eye on training data only)
    names = json.load(open(os.path.join(a.data, "names.json")))
    gt = np.load(os.path.join(a.data, "a2s_gt.npy"), mmap_mode="r")
    rows = []
    for i in np.random.default_rng(1).choice(len(names), 4, replace=False):
        g = np.ascontiguousarray(gt[i])
        rows.append(np.hstack([g, (synth_hand(g, np.random.default_rng(int(i))) * 255).astype(np.uint8)]))
    cv2.imwrite(a.out, np.vstack(rows))
    inks = [(synth_hand(np.ascontiguousarray(gt[i]), np.random.default_rng(int(i))) < 0.5).mean() for i in np.random.default_rng(2).choice(len(names), 200, replace=False)]
    print(f"synthetic ink fraction over 200 training triplets: mean {np.mean(inks):.4f}, median {np.median(inks):.4f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["preview", "train", "apply", "synth"])
    p.add_argument("--data", default="")
    p.add_argument("--out", required=True)
    p.add_argument("--no_hand", action="store_true")
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--val_every", type=int, default=1000)
    p.add_argument("--test", default="")
    p.add_argument("--names", default="")
    p.add_argument("--hand_dir", default="")
    p.add_argument("--T", default="")
    p.add_argument("--T0", default="")
    a = p.parse_args()
    {"preview": preview, "train": train, "apply": apply, "synth": synth}[a.cmd](a)


if __name__ == "__main__":
    main()
