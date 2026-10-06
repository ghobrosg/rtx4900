"""Frozen SEA-RAFT wrapper. Expects the vendored repo at models/SEA-RAFT."""
import os
import sys

import torch
import torch.nn.functional as F

REPO = os.path.join(os.path.dirname(__file__), "..", "models", "SEA-RAFT")
DEFAULT_CFG = "config/eval/spring-M.json"
DEFAULT_HF = "MemorySlices/Tartan-C-T-TSKH-spring540x960-M"  # Tartan-C-T-TSKH (includes Sintel)


def load_searaft(device, cfg=DEFAULT_CFG, hf_id=DEFAULT_HF, ckpt=None, scale=1, freeze=True):
    repo = os.path.abspath(REPO)
    for p in (repo, os.path.join(repo, "core")):
        if p not in sys.path:
            sys.path.insert(0, p)
    from config.parser import json_to_args
    from raft import RAFT
    from utils.utils import load_ckpt

    args = json_to_args(os.path.join(repo, cfg))
    args.scale = scale  # upsample 2**scale before flow; 1 suits Vimeo's 448x256
    if ckpt:
        model = RAFT(args)
        load_ckpt(model, ckpt)
    else:
        model = RAFT.from_pretrained(hf_id, args=args)
    model = model.to(device)
    if freeze:
        model.eval().requires_grad_(False)
    return model


def estimate_flow(model, i0, i1):
    """i0, i1: Bx3xHxW in [0,1]. Returns flow I0->I1 at input resolution (pixels)."""
    s = model.args.scale
    a = F.interpolate(i0 * 255.0, scale_factor=2 ** s, mode="bilinear", align_corners=False)
    b = F.interpolate(i1 * 255.0, scale_factor=2 ** s, mode="bilinear", align_corners=False)
    out = model(a, b, iters=model.args.iters, test_mode=True)
    flow = out["flow"][-1]
    f = 0.5 ** s
    return F.interpolate(flow, scale_factor=f, mode="bilinear", align_corners=False) * f
