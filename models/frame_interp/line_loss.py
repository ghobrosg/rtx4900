"""Edge / line-fidelity loss terms for animation interpolation (RESEARCH_LOG.md section 43).

Prior art: line-proximity and distance-transform losses for animation interpolation exist (EISAI, ECCV 2022; thin-plate-spline line inbetweening); gradient losses
against blur are classic. These are simple differentiable implementations used for a controlled comparison, not a new loss.

edge_l1:        L1 between Sobel gradient magnitudes of prediction and target.
line_proximity: (a) predicted soft edges are penalised in proportion to their distance from the nearest target edge (distance transform of the target edge
                map, truncated at `cap` px and scaled to [0, 1]); (b) target edge pixels that have no predicted edge within k//2 px are penalised
                (max-pooled predicted soft edges, fraction of uncovered target edge pixels). The distance transform is computed on the target only (no gradient).
All inputs Bx3xHxW in [0, 1].
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F


def sobel_mag(x):
    g = x.mean(1, keepdim=True)
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=x.dtype, device=x.device).view(1, 1, 3, 3) / 4
    ky = kx.transpose(2, 3)
    g = F.pad(g, (1, 1, 1, 1), mode="replicate")
    return torch.sqrt(F.conv2d(g, kx) ** 2 + F.conv2d(g, ky) ** 2 + 1e-6)


def edge_l1(pred, gt):
    return (sobel_mag(pred) - sobel_mag(gt)).abs().mean()


@torch.no_grad()
def _target_edges(gt, thr, cap):
    m = sobel_mag(gt) > thr
    arr = (~m).squeeze(1).cpu().numpy().astype(np.uint8)
    dt = np.stack([cv2.distanceTransform(a, cv2.DIST_L2, 3) for a in arr])
    return torch.from_numpy(dt).to(gt.device)[:, None].clamp(max=cap) / cap, m.float()


def line_proximity(pred, gt, thr=0.1, cap=8.0, k=5):
    dt, m = _target_edges(gt, thr, cap)
    ep = sobel_mag(pred).clamp(max=1.0)
    far = (ep * dt).mean()
    cover = F.max_pool2d(ep, k, 1, k // 2)
    missed = (m * (1.0 - cover)).sum() / m.sum().clamp(min=1.0)
    return far + missed


def stray_penalty(pred, gt, thr=0.1, cap=8.0):
    """Precision half of line_proximity only (RESEARCH_LOG.md section 75, round 7): predicted soft edges are penalised in proportion to their distance from the nearest
    target edge (truncated at `cap` px). It never asks for more edges, so unlike the recall half it cannot reward adding lines; it targets the stray-edge rate."""
    dt, _ = _target_edges(gt, thr, cap)
    return (sobel_mag(pred).clamp(max=1.0) * dt).mean()


if __name__ == "__main__":  # unit test: a line shifted by 3 px must score worse than the aligned line, and a blurred line worse than a sharp one
    torch.manual_seed(0)
    H = W = 64
    gt = torch.zeros(1, 3, H, W)
    gt[..., 30:33, :] = 1.0  # horizontal white line
    aligned, shifted = gt.clone(), torch.zeros_like(gt)
    shifted[..., 33:36, :] = 1.0
    blurred = F.avg_pool2d(gt, 9, 1, 4)
    for name, f in (("edge_l1", edge_l1), ("line_proximity", line_proximity)):
        a, s, b = f(aligned, gt).item(), f(shifted, gt).item(), f(blurred, gt).item()
        print(f"{name}: aligned {a:.4f}, shifted {s:.4f}, blurred {b:.4f}")
        assert a < s and a < b, f"{name}: ordering violated"
    print("unit test passed")
