import torch


def psnr(pred, gt):
    mse = ((pred.clamp(0, 1) - gt) ** 2).flatten(1).mean(1)
    return (-10 * torch.log10(mse.clamp(min=1e-10))).mean()
