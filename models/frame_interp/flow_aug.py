"""Training-time flow corruption for Model B (RESEARCH_LOG.md section 15).

Corrupts the flows that feed both the generator's flow channels and the splatting. Uses its own random generators so
that turning augmentation on does not change the data order of the training loader.
"""
import math

import torch
import torch.nn.functional as F


def smooth_noise(B, H, W, sigma, gen):
    """Spatially smooth random flow field (correlation ~16 px), std `sigma` px per sample (scalar or length-B tensor)."""
    lo = torch.randn(B, 2, max(H // 16, 1), max(W // 16, 1), generator=gen, device=gen.device)
    f = F.interpolate(lo, size=(H, W), mode="bilinear", align_corners=False)
    f = f / f.flatten(1).std(1).view(B, 1, 1, 1).clamp(min=1e-6)
    return f * torch.as_tensor(sigma, device=f.device, dtype=f.dtype).view(-1, 1, 1, 1)


def augment_flows(f01, f10, gen_dev, gen_cpu, p=0.5, sigma_max=3.0, patch_max=24.0):
    """Each sample is corrupted with probability p, by smooth noise (sigma ~ U(0, sigma_max)) or by 1-4 local patches
    (side 32-96 px) set to a random constant vector of length ~ U(0, patch_max). f01, f10: Bx2xHxW. Returns copies."""
    B, _, H, W = f01.shape
    dev = f01.device
    f01, f10 = f01.clone(), f10.clone()
    hit = torch.rand(B, generator=gen_cpu) < p
    noise = torch.rand(B, generator=gen_cpu) < 0.5
    sigma = torch.rand(B, generator=gen_cpu) * sigma_max * (hit & noise).float()
    if bool((hit & noise).any()):
        s = sigma.to(dev)
        f01 += smooth_noise(B, H, W, s, gen_dev)
        f10 += smooth_noise(B, H, W, s, gen_dev)
    for i in torch.nonzero(hit & ~noise).flatten().tolist():
        for _ in range(int(torch.randint(1, 5, (1,), generator=gen_cpu))):
            size = min(int(torch.randint(32, 97, (1,), generator=gen_cpu)), H, W)
            y = int(torch.randint(0, H - size + 1, (1,), generator=gen_cpu))
            x = int(torch.randint(0, W - size + 1, (1,), generator=gen_cpu))
            m = float(torch.rand(1, generator=gen_cpu)) * patch_max
            for f in (f01, f10):
                th = float(torch.rand(1, generator=gen_cpu)) * 2 * math.pi
                f[i, :, y:y + size, x:x + size] = torch.tensor([m * math.cos(th), m * math.sin(th)], device=dev).view(2, 1, 1)
    return f01, f10
