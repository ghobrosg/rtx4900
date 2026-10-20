"""Animation-stage training on ATD-12K with a frozen SEA-RAFT (RESEARCH_LOG.md section 25).

--model A : image-only generator (6 input channels), animation images only.
--model B : flow-guided generator (16 channels); both flows are computed live by a FROZEN SEA-RAFT from the endpoint frames and the generator is
            trained on L1 reconstruction (the frozen-SEA-RAFT version of the Model C control). The SEA-RAFT weights are saved unchanged next to
            the generator (raft_best.pth / raft_last.pth, config.json kind "model_c") so inference/compare.py and interpolate.py load it automatically.
Both start from a Vimeo-trained generator (--init_gen). Checkpoint selection by validation PSNR on held-out training triplets (full frames, height 540, widths vary);
the step-0 model is the first candidate. The test triplets are never used here.
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))  # repo root
from models.frame_interp.atd12k import Atd12k, split_atd
from models.frame_interp.inputs import build_input
from models.frame_interp.metrics import psnr
from models.frame_interp.searaft import estimate_flow, load_searaft
from models.frame_interp.unet import UNet

DEFAULT_HF = "MemorySlices/Tartan-C-T-TSKH432x960-M"
DEFAULT_CFG = "config/eval/sintel-M.json"


def load_gen(path, dev, model):
    sd = torch.load(path, map_location="cpu", weights_only=True)
    chs, i = [], 0
    while f"enc.{i}.0.weight" in sd:
        chs.append(sd[f"enc.{i}.0.weight"].shape[0])
        i += 1
    in_ch = sd["enc.0.0.weight"].shape[1]
    if in_ch != {"A": 6, "B": 16}[model]:
        raise SystemExit(f"{path}: {in_ch} input channels do not match --model {model}")
    net = UNet(in_ch, chs=tuple(chs))
    net.load_state_dict(sd)
    cfg = os.path.join(os.path.dirname(os.path.abspath(path)), "config.json")
    scale = float(json.load(open(cfg)).get("flow_scale", 1.0)) if os.path.exists(cfg) else 1.0
    return net.to(dev), scale


def run_inputs(model, raft, i0, i1, flow_scale):
    if model == "A":
        return build_input("A", i0, i1, None, None)
    with torch.no_grad():
        f01, f10 = estimate_flow(raft, i0, i1), estimate_flow(raft, i1, i0)
    return build_input("B", i0, i1, f01, f10, flow_scale)


@torch.no_grad()
def validate(net, raft, loader, dev, model, flow_scale):
    net.eval()
    tot, n = 0.0, 0
    for b in loader:
        i0, i1, gt = (b[k].to(dev) for k in ("i0", "i1", "gt"))
        x = run_inputs(model, raft, i0, i1, flow_scale)
        H, W = x.shape[-2:]
        x = torch.nn.functional.pad(x, (0, (-W) % 8, 0, (-H) % 8), mode="replicate")  # the U-Net pools three times
        pred = net(x)[..., :H, :W].clamp(0, 1)
        tot += psnr(pred, gt, reduce=False).sum().item()
        n += len(gt)
    net.train()
    return tot / n


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--atd_root", required=True, help="folder that contains datasets/train_10k")
    p.add_argument("--model", choices=["A", "B"], required=True)
    p.add_argument("--init_gen", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--out", default="runs")
    p.add_argument("--raft_hf", default=DEFAULT_HF)
    p.add_argument("--raft_cfg", default=DEFAULT_CFG)
    p.add_argument("--raft_scale", type=int, default=0)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--crop", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--val_every", type=int, default=2000)
    p.add_argument("--n_val", type=int, default=500)
    p.add_argument("--val_bs", type=int, default=1, help="validation frames have different widths, so batch 1")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda")
    net, flow_scale = load_gen(a.init_gen, dev, a.model)
    raft = load_searaft(dev, cfg=a.raft_cfg, hf_id=a.raft_hf, scale=a.raft_scale, freeze=True) if a.model == "B" else None
    tr_names, va_names = split_atd(a.atd_root, a.n_val)
    tr = DataLoader(Atd12k(a.atd_root, tr_names, True, a.crop), a.bs, shuffle=True, num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0)
    va = DataLoader(Atd12k(a.atd_root, va_names, False), a.val_bs, num_workers=min(a.workers, 4))
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    run = os.path.join(a.out, a.name)
    os.makedirs(run, exist_ok=True)
    cfg = dict(vars(a), model=a.model, flow_scale=flow_scale, kind="model_c" if a.model == "B" else "animation_A")
    json.dump(cfg, open(os.path.join(run, "config.json"), "w"), indent=2)
    print(f"{a.model}: init {a.init_gen}; {len(tr_names)} train / {len(va_names)} validation triplets; flow_scale {flow_scale}; "
          f"{'frozen SEA-RAFT ' + a.raft_hf + ' scale ' + str(a.raft_scale) if raft is not None else 'no flow'}", flush=True)

    def save(tag):
        torch.save(net.state_dict(), os.path.join(run, f"{tag}.pth"))
        if raft is not None:
            torch.save(raft.state_dict(), os.path.join(run, f"raft_{tag}.pth"))

    v = validate(net, raft, va, dev, a.model, flow_scale)
    print(f"step 0 val PSNR {v:.3f}", flush=True)
    best, step = v, 0
    save("best"); save("last")
    net.train()
    t_last = time.time()
    while step < a.steps:
        for b in tr:
            i0, i1, gt = (b[k].to(dev, non_blocking=True) for k in ("i0", "i1", "gt"))
            loss = (net(run_inputs(a.model, raft, i0, i1, flow_scale)) - gt).abs().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            if step % 100 == 0:
                now = time.time()
                print(f"step {step} L1 {loss.item():.4f} | {100 / (now - t_last):.2f} steps/s, peak GPU mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
                t_last = now
            if step % a.val_every == 0 or step == a.steps:
                v = validate(net, raft, va, dev, a.model, flow_scale)
                print(f"step {step} val PSNR {v:.3f}", flush=True)
                save("last")
                if v > best:
                    best = v
                    save("best")
            if step >= a.steps:
                break
    print(f"best val PSNR {best:.3f}")


if __name__ == "__main__":
    main()
