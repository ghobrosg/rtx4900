"""Shared helpers for inference/: device choice, checkpoint loading, padding,
flow estimation and image I/O. Works on CUDA, Apple MPS and CPU."""
import json
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)  # repo root, so `models.frame_interp` resolves
from models.frame_interp.inputs import IN_CH, build_input
from models.frame_interp.searaft import estimate_flow, load_searaft
from models.frame_interp.unet import UNet

SEARAFT_CORE = os.path.join(ROOT, "models", "SEA-RAFT", "core")
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
MODEL_OF_CH = {v: k for k, v in IN_CH.items()}


def run_dir(prefix):
    """New timestamped output folder: inference/results/<prefix>_<YYYYmmdd_HHMMSS>/."""
    import datetime
    d = os.path.join(RESULTS, f"{prefix}_{datetime.datetime.now():%Y%m%d_%H%M%S}")
    os.makedirs(d, exist_ok=True)
    return d


def pick_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync(dev):
    """Wait for queued GPU work, so wall-clock timings are honest."""
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()


def load_generator(ckpt, device):
    """Rebuild the U-Net from a state_dict saved by train_generator.py.
    Model type (A/B) and channel widths are read from the weight shapes."""
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    in_ch = sd["enc.0.0.weight"].shape[1]
    if in_ch not in MODEL_OF_CH:
        raise ValueError(f"{ckpt}: first conv takes {in_ch} channels, expected one of {IN_CH}")
    chs, i = [], 0
    while f"enc.{i}.0.weight" in sd:
        chs.append(sd[f"enc.{i}.0.weight"].shape[0])
        i += 1
    net = UNet(in_ch, chs=tuple(chs))
    net.load_state_dict(sd)
    net.flow_scale = read_flow_scale(ckpt, MODEL_OF_CH[in_ch])  # pass to build_input(..., flow_scale=net.flow_scale)
    # the flow network trained together with this generator (Model C), or None; kept out of the module tree so that
    # parameter counts and state_dict() still describe the generator only
    net.__dict__["raft"] = load_model_c_raft(ckpt, device)
    return net.to(device).eval(), MODEL_OF_CH[in_ch]


def load_model_c_raft(ckpt, device):
    """SEA-RAFT fine-tuned jointly with this generator by scripts/train_flow_finetune.py, or None for any other
    checkpoint. Looks for raft_<tag>.pth next to <tag>.pth, and config.json with kind == "model_c"."""
    d = os.path.dirname(os.path.abspath(ckpt))
    raft_path = os.path.join(d, f"raft_{os.path.splitext(os.path.basename(ckpt))[0]}.pth")
    cfg = os.path.join(d, "config.json")
    if not (os.path.exists(raft_path) and os.path.exists(cfg)):
        return None
    with open(cfg) as f:
        c = json.load(f)
    if c.get("kind") != "model_c":
        return None
    return load_searaft(device, cfg=c["raft_cfg"], hf_id=c["raft_hf"], ckpt=raft_path, scale=c["raft_scale"])


def read_flow_scale(ckpt, model_type):
    """Flow-input divisor the checkpoint was trained with, from config.json next to it (written by
    train_generator.py). Checkpoints without one are assumed to use 1.0 (raw flow), as all early runs did."""
    cfg = os.path.join(os.path.dirname(os.path.abspath(ckpt)), "config.json")
    if os.path.exists(cfg):
        with open(cfg) as f:
            return float(json.load(f).get("flow_scale", 1.0))
    if model_type == "B":
        print(f"warning: no config.json next to {ckpt}; assuming flow_scale 1.0. "
              "If this model was trained with --flow_scale != 1 its predictions will be wrong.")
    return 1.0


def pad_to(x, m=8):
    """Replicate-pad H and W up to a multiple of m (the U-Net pools 3 times)."""
    H, W = x.shape[-2:]
    return F.pad(x, (0, (-W) % m, 0, (-H) % m), mode="replicate")


def flows(raft, i0, i1):
    """Bidirectional flow (F01, F10) in one batched SEA-RAFT call."""
    f = estimate_flow(raft, torch.cat([i0, i1]), torch.cat([i1, i0]))
    return f.chunk(2)


class Interpolator:
    """Trained generator plus, for Model B, frozen SEA-RAFT. Call with two
    Bx3xHxW frames in [0,1] of any size; returns the predicted middle frame."""

    def __init__(self, ckpt, device, raft=None, raft_scale=1):
        self.device = device
        self.net, self.model_type = load_generator(ckpt, device)
        self.raft = raft if raft is not None else self.net.__dict__["raft"]  # Model C brings its own flow network
        if self.model_type == "B" and self.raft is None:
            self.raft = load_searaft(device, scale=raft_scale)

    @torch.no_grad()
    def __call__(self, i0, i1):
        H, W = i0.shape[-2:]
        i0, i1 = pad_to(i0), pad_to(i1)
        f01 = f10 = None
        if self.model_type == "B":
            f01, f10 = flows(self.raft, i0, i1)
        out = self.net(build_input(self.model_type, i0, i1, f01, f10, self.net.flow_scale))
        return out[..., :H, :W].clamp(0, 1)


def from_bgr(bgr):
    """HxWx3 uint8 BGR (OpenCV) -> 3xHxW float RGB in [0,1]."""
    return torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255.0


def to_bgr(img):
    """3xHxW float RGB in [0,1] -> HxWx3 uint8 BGR (OpenCV)."""
    a = (img.clamp(0, 1) * 255.0 + 0.5).byte().permute(1, 2, 0).cpu().numpy()
    return cv2.cvtColor(a, cv2.COLOR_RGB2BGR)


def to_rgb_np(img):
    """3xHxW float tensor -> HxWx3 float numpy, for matplotlib."""
    return img.clamp(0, 1).permute(1, 2, 0).cpu().numpy()


def read_image(path):
    bgr = cv2.imread(path)
    if bgr is None:
        raise FileNotFoundError(f"could not read image: {path}")
    return from_bgr(bgr)


def write_image(path, img):
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    cv2.imwrite(path, to_bgr(img))


def flow_to_rgb(flow):
    """2xHxW flow -> HxWx3 uint8 RGB using SEA-RAFT's colour wheel."""
    if SEARAFT_CORE not in sys.path:
        sys.path.insert(0, SEARAFT_CORE)
    from utils.flow_viz import flow_to_image
    return flow_to_image(flow.float().permute(1, 2, 0).cpu().numpy().astype(np.float32))
