import torch
import torch.nn.functional as F


def psnr(pred, gt, reduce=True):
    """PSNR in dB for images in [0,1]. reduce=False returns one value per sample."""
    mse = ((pred.clamp(0, 1) - gt) ** 2).flatten(1).mean(1)
    v = -10 * torch.log10(mse.clamp(min=1e-10))
    return v.mean() if reduce else v


def ssim(pred, gt, reduce=True):
    """SSIM (Wang et al. 2004): 11x11 Gaussian window, sigma 1.5, RGB in [0,1],
    averaged over channels and valid (unpadded) positions."""
    pred, gt = pred.clamp(0, 1).float(), gt.float()
    C = pred.shape[1]
    x = torch.arange(11, dtype=torch.float32, device=pred.device) - 5
    g = torch.exp(-x ** 2 / (2 * 1.5 ** 2))
    g = g / g.sum()
    w = (g[:, None] * g[None, :]).expand(C, 1, 11, 11).contiguous()
    blur = lambda t: F.conv2d(t, w, groups=C)
    mx, my = blur(pred), blur(gt)
    sxx = blur(pred * pred) - mx ** 2
    syy = blur(gt * gt) - my ** 2
    sxy = blur(pred * gt) - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (sxx + syy + c2))
    v = s.flatten(1).mean(1)
    return v.mean() if reduce else v
