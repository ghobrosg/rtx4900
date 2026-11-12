"""Simulated inbetween sketches and a sketch input for AMT (RESEARCH_LOG.md section 82).

Sketch of a frame: its dark-line map (grey level more than 0.08 below the 15x15 local mean; the same extractor as section 78), optionally made rough: a smooth
random displacement (amplitude `amp` px, correlation length about 20 px) and a share `drop` of the stroke components deleted. A sketch is one channel with
lines = 1 and background = 0, so an all-zero sketch means "no sketch". Training and testing use these same functions.

`add_sketch_input(model)` gives AMT's context encoder (`model.encoder`, whose features feed every decoder level) a sketch path (see SketchEncoder; version 2)
with zero initial weights, so the patched model starts exactly as the pretrained one. AMT's correlation encoder (`model.feat_encoder`) is left unchanged, so motion
matching does not see the sketch. Set `model.encoder.sketch` (B x 1 x H x W, same size as the images passed to the model) before each forward pass.
"""
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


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


def roughen_grey(grey, rng, amp=3.0, drop=0.3, ink_thr=0.3):
    """Section 85: rough version of a GREY sketch (1 = white, dark = lines, e.g. Anime2Sketch) without binarising: stroke components (ink > ink_thr) deleted
    with probability `drop` together with their faint halo (the deleted strokes dilated by 2 px), the remaining grey ink displaced by the same kind of smooth
    random field as `roughen`. Returns grey in [0, 1]. (Amendment before any run: at ink > 0.1 the faint halo joined all strokes into one component.)"""
    h, w = grey.shape
    ink = (1.0 - grey).astype(np.float32)
    if drop > 0:
        n, cc = cv2.connectedComponents((ink > ink_thr).astype(np.uint8), connectivity=8)
        d = rng.rand(n) < drop
        d[0] = False
        gone = cv2.dilate(d[cc].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        ink = np.where(gone, 0.0, ink).astype(np.float32)
    if amp > 0:
        dx, dy = (cv2.GaussianBlur(rng.randn(h, w).astype(np.float32), (0, 0), 20) for _ in range(2))
        s = amp / max(np.abs(dx).max(), np.abs(dy).max(), 1e-6)
        xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        ink = cv2.remap(ink, xs + s * dx, ys + s * dy, cv2.INTER_LINEAR)
    return np.clip(1.0 - ink, 0, 1)


def sketch_tensor(mask):
    """boolean H x W mask -> 1 x H x W float tensor, lines = 1, softened with a Gaussian of sigma 1."""
    return torch.from_numpy(cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.0))[None]


class SketchEncoder(nn.Module):
    """Version 2 (section 82 amendment): the colour path is AMT's encoder unchanged; a separate sketch path adds, at every pyramid level, a zero-initialised
    3x3 convolution of the sketch (resized to that level) to the level's output, so the model starts exactly as the pretrained one. The sketch parameters
    (`sketch_parameters()`) get their own, larger learning rate: version 1 put the sketch into the first convolution at the base learning rate and its
    weights stayed near zero (the sketch was ignored)."""
    def __init__(self, enc):
        super().__init__()
        self.enc = enc
        self.sketch = None
        self.sk = nn.ModuleList()
        for idx in range(len(enc.channels)):
            c = nn.Conv2d(1, enc.channels[idx], 3, 1, 1, bias=False)
            nn.init.zeros_(c.weight)
            self.sk.append(c)

    @property
    def channels(self):
        return self.enc.channels

    def sketch_parameters(self):
        return list(self.sk.parameters())

    def forward(self, x):
        fs, in_x = [], x
        s = self.sketch
        for idx in range(len(self.enc.channels)):
            out = getattr(self.enc, f"pyramid{idx + 1}")(in_x)
            if s is not None:
                out = out + self.sk[idx](F.interpolate(s.to(out.dtype), size=out.shape[-2:], mode="area"))
            fs.append(out)
            in_x = out
        return fs


def add_sketch_input(model):
    model.encoder = SketchEncoder(model.encoder)
    return model.encoder
