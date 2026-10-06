import torch


def build_input(model_type, i0, i1, f01, f10):
    """A: 6ch [I0,I1]. B: 16ch [I0,I1,F01,F10,warp0,warp1]."""
    if model_type == "A":
        return torch.cat([i0, i1], 1)
    from .splatting import midpoint_images
    w0, w1 = midpoint_images(i0, i1, f01, f10)
    return torch.cat([i0, i1, f01, f10, w0, w1], 1)


IN_CH = {"A": 6, "B": 16}
