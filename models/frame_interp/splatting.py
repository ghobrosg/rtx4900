"""Forward splatting of endpoint frames to the temporal midpoint.

Under linear motion, a pixel at x in I0 lands at x + 0.5*F01(x) at t=0.5 (and
likewise for I1 with F10). Forward warping creates two artifacts that are
handled explicitly here:

* collisions: several source pixels land on one target pixel. Resolved with
  softmax weights exp(z), where z is -alpha * photometric error between a
  frame and its backward-warped partner (Niklaus & Liu, Softmax Splatting).
  Occluded (inconsistent) pixels get a small z and lose the collision.
* holes: target pixels that nothing lands on. Detected via the bilinear
  coverage map, filled by iterated masked 3x3 averaging, with a final
  fallback to the plain average of the two endpoint frames.
"""
import torch
import torch.nn.functional as F

ALPHA = 20.0
HOLE_THRESH = 0.1


def backwarp(img, flow):
    """Sample img at x + flow(x). img: BxCxHxW, flow: Bx2xHxW (pixels, x then y)."""
    B, _, H, W = img.shape
    ys, xs = torch.meshgrid(
        torch.arange(H, device=img.device, dtype=img.dtype),
        torch.arange(W, device=img.device, dtype=img.dtype),
        indexing="ij",
    )
    gx = (xs[None] + flow[:, 0]) * 2.0 / max(W - 1, 1) - 1.0
    gy = (ys[None] + flow[:, 1]) * 2.0 / max(H - 1, 1) - 1.0
    grid = torch.stack([gx, gy], dim=-1)
    return F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=True)


def splat(src, flow, z):
    """Bilinear forward splat with softmax weights.

    src: BxCxHxW, flow: Bx2xHxW, z: Bx1xHxW (importance, higher wins collisions).
    Returns (warped BxCxHxW, coverage Bx1xHxW). coverage is the summed bilinear
    weight, so ~1 where covered and ~0 at holes, independent of z.
    Differentiable w.r.t. src, flow and z.
    """
    B, C, H, W = src.shape
    ys, xs = torch.meshgrid(
        torch.arange(H, device=src.device, dtype=src.dtype),
        torch.arange(W, device=src.device, dtype=src.dtype),
        indexing="ij",
    )
    x = xs[None] + flow[:, 0]
    y = ys[None] + flow[:, 1]
    x0, y0 = torch.floor(x), torch.floor(y)
    ez = torch.exp(z.clamp(-30.0, 30.0))[:, 0]  # B,H,W

    vals = torch.cat([src * ez[:, None], ez[:, None], torch.ones_like(ez)[:, None]], dim=1)
    vals = vals.permute(0, 2, 3, 1).reshape(B * H * W, C + 2)
    out = torch.zeros(B * H * W, C + 2, device=src.device, dtype=src.dtype)
    boff = (torch.arange(B, device=src.device) * H * W).view(B, 1, 1)

    for dx in (0, 1):
        for dy in (0, 1):
            xi, yi = x0 + dx, y0 + dy
            wb = (1 - (x - xi).abs()).clamp(min=0) * (1 - (y - yi).abs()).clamp(min=0)
            valid = (xi >= 0) & (xi <= W - 1) & (yi >= 0) & (yi <= H - 1)
            wb = wb * valid.to(src.dtype)
            idx = (boff + yi.clamp(0, H - 1).long() * W + xi.clamp(0, W - 1).long()).reshape(-1)
            out.index_add_(0, idx, vals * wb.reshape(-1, 1))

    out = out.view(B, H, W, C + 2).permute(0, 3, 1, 2)
    warped = out[:, :C] / (out[:, C : C + 1] + 1e-8)
    return warped, out[:, C + 1 : C + 2]


def fill_holes(img, mask, fallback, iters=8):
    """Fill pixels where mask==0 by masked 3x3 averaging, then fallback."""
    m = mask.to(img.dtype)
    for _ in range(iters):
        num = F.avg_pool2d(img * m, 3, 1, 1)
        den = F.avg_pool2d(m, 3, 1, 1)
        has = den > 1e-6
        img = torch.where(m > 0, img, num / den.clamp(min=1e-6))
        m = torch.maximum(m, has.to(m.dtype))
    return torch.where(m > 0, img, fallback)


def midpoint_images(i0, i1, f01, f10, alpha=ALPHA):
    """Approximate I_{1/2} from each endpoint. Returns (w0, w1), each Bx3xHxW.

    i0, i1 in [0,1]; f01/f10 are the full-interval flows I0->I1 and I1->I0.
    """
    with torch.autocast(device_type=i0.device.type, enabled=False):
        i0, i1, f01, f10 = i0.float(), i1.float(), f01.float(), f10.float()
        z0 = -alpha * (i0 - backwarp(i1, f01)).abs().mean(1, keepdim=True)
        z1 = -alpha * (i1 - backwarp(i0, f10)).abs().mean(1, keepdim=True)
        w0, c0 = splat(i0, 0.5 * f01, z0)
        w1, c1 = splat(i1, 0.5 * f10, z1)
        fb = 0.5 * (i0 + i1)
        w0 = fill_holes(w0, c0 > HOLE_THRESH, fb)
        w1 = fill_holes(w1, c1 > HOLE_THRESH, fb)
    return w0, w1
