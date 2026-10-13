"""Frozen SEA-RAFT wrapper. Expects the vendored repo at models/SEA-RAFT."""
import os
import sys

import torch
import torch.nn.functional as F

REPO = os.path.join(os.path.dirname(__file__), "..", "SEA-RAFT")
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


def _run(model, i0, i1):
    s = model.args.scale
    a = F.interpolate(i0 * 255.0, scale_factor=2 ** s, mode="bilinear", align_corners=False)
    b = F.interpolate(i1 * 255.0, scale_factor=2 ** s, mode="bilinear", align_corners=False)
    return model(a, b, iters=model.args.iters, test_mode=True), 0.5 ** s


def estimate_flow(model, i0, i1):
    """i0, i1: Bx3xHxW in [0,1]. Returns flow I0->I1 at input resolution (pixels)."""
    out, f = _run(model, i0, i1)
    return F.interpolate(out["flow"][-1], scale_factor=f, mode="bilinear", align_corners=False) * f


def estimate_flow_unc(model, i0, i1):
    """Like estimate_flow, but also returns SEA-RAFT's predicted uncertainty.

    Returns (flow Bx2xHxW, unc Bx1xHxW) at input resolution. unc is SEA-RAFT's own
    heatmap (custom.py:get_heatmap): its flow-error model is a two-component Laplace mixture
    (info channels 0-1 = mixture logits, 2-3 = raw log_b of the large-b and small-b
    components); unc = sum_k softmax(logits)_k * clamp(log_b_k), with the large-b component
    clamped to [0, var_max] and the small-b one to [var_min, 0]. Larger = less certain.
    Computed at the model's working resolution, then area-averaged down to the input
    resolution, as upstream does (no rescaling of the values).
    """
    out, f = _run(model, i0, i1)
    flow = F.interpolate(out["flow"][-1], scale_factor=f, mode="bilinear", align_corners=False) * f
    info, args = out["info"][-1], model.args
    w = info[:, :2].softmax(dim=1)
    lb0 = info[:, 2].clamp(0, args.var_max)
    lb1 = info[:, 3].clamp(args.var_min, 0)
    unc = (w[:, 0] * lb0 + w[:, 1] * lb1)[:, None]
    return flow, F.interpolate(unc, scale_factor=f, mode="area")
