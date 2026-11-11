"""Simulated inbetween sketches and a sketch input for AMT (RESEARCH_LOG.md section 82).

Sketch of a frame: its dark-line map (grey level more than 0.08 below the 15x15 local mean; the same extractor as section 78), optionally made rough: a smooth
random displacement (amplitude `amp` px, correlation length about 20 px) and a share `drop` of the stroke components deleted. A sketch is one channel with
lines = 1 and background = 0, so an all-zero sketch means "no sketch". Training and testing use these same functions.

`add_sketch_input(model)` gives AMT's context encoder (`model.encoder`, whose features feed every decoder level) a fourth input channel for the sketch, with
zero initial weights, so the patched model starts exactly as the pretrained one. AMT's correlation encoder (`model.feat_encoder`) is left unchanged, so motion
matching does not see the sketch. Set `model.encoder.sketch` (B x 1 x H x W, same size as the images passed to the model) before each forward pass.
"""
import cv2
import numpy as np
import torch
import torch.nn as nn


def line_mask(img):
    """img H x W x 3 float in [0, 1] -> boolean dark-line mask."""
    g = cv2.cvtColor(img.astype(np.float32), cv2.COLOR_RGB2GRAY)
    return g < cv2.blur(g, (15, 15)) - 0.08


def roughen(mask, rng, amp=3.0, drop=0.3):
    h, w = mask.shape
    keep = mask
    if drop > 0:
        n, cc = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
        d = rng.rand(n) < drop
        d[0] = True
        keep = (~d[cc]) & mask
    if amp <= 0:
        return keep
    dx, dy = (cv2.GaussianBlur(rng.randn(h, w).astype(np.float32), (0, 0), 20) for _ in range(2))
    s = amp / max(np.abs(dx).max(), np.abs(dy).max(), 1e-6)
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(keep.astype(np.float32), xs + s * dx, ys + s * dy, cv2.INTER_LINEAR) > 0.5


def sketch_tensor(mask):
    """boolean H x W mask -> 1 x H x W float tensor, lines = 1, softened with a Gaussian of sigma 1."""
    return torch.from_numpy(cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.0))[None]


class SketchEncoder(nn.Module):
    def __init__(self, enc):
        super().__init__()
        self.enc = enc
        self.sketch = None
        c = enc.pyramid1[0][0]
        new = nn.Conv2d(4, c.out_channels, c.kernel_size, c.stride, c.padding, bias=c.bias is not None)
        with torch.no_grad():
            new.weight.zero_()
            new.weight[:, :3] = c.weight
            if c.bias is not None:
                new.bias.copy_(c.bias)
        enc.pyramid1[0][0] = new

    @property
    def channels(self):
        return self.enc.channels

    def forward(self, x):
        s = self.sketch if self.sketch is not None else torch.zeros_like(x[:, :1])
        return self.enc(torch.cat([x, s.to(x.dtype)], 1))


def add_sketch_input(model):
    model.encoder = SketchEncoder(model.encoder)
    return model.encoder
