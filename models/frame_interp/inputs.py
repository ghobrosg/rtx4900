import torch


def build_input(model_type, i0, i1, f01, f10, flow_scale=1.0):
    """A: 6ch [I0,I1]. B: 16ch [I0,I1,F01,F10,warp0,warp1].

    flow_scale divides the two flow channels fed to the network (default 1.0 = raw pixels, the original
    behaviour). The splatted warps always use the unscaled flows. Checkpoints trained with
    flow_scale != 1 must be run with the same value (see run_dir/config.json written by train_generator.py).
    """
    if model_type == "A":
        return torch.cat([i0, i1], 1)
    from .splatting import midpoint_images
    w0, w1 = midpoint_images(i0, i1, f01, f10)
    return torch.cat([i0, i1, f01 / flow_scale, f10 / flow_scale, w0, w1], 1)


IN_CH = {"A": 6, "B": 16}
