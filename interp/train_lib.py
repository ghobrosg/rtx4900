import torch


def build_input(model_type, i0, i1, f01, f10):
    """A: 6ch [I0,I1]. B: 16ch [I0,I1,F01,F10,warp0,warp1]."""
    if model_type == "A":
        return torch.cat([i0, i1], 1)
    from .splat import midpoint_images
    w0, w1 = midpoint_images(i0, i1, f01, f10)
    return torch.cat([i0, i1, f01, f10, w0, w1], 1)


IN_CH = {"A": 6, "B": 16}


def psnr(pred, gt):
    mse = ((pred.clamp(0, 1) - gt) ** 2).flatten(1).mean(1)
    return (-10 * torch.log10(mse.clamp(min=1e-10))).mean()
