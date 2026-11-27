"""Stage 2 of the pipeline trials (ToonCrafter side; ToonCrafter venv, run from the ToonCrafter_with_SketchGuidance checkout).

Change A, "AMT-anchored generation": at every DDIM step, frame 8's latent OUTSIDE AMT's uncertain region is replaced by AMT's frame encoded and
noised to the current step (the sampler's own mask / x0 blending, lvdm/models/samplers/ddim.py lines 173-180, with clean_cond=False so x0 is
noised; ToonCrafter's batch_ddim_sampling hard-codes clean_cond=True, so this script uses its own copy of that function with only that changed).
Inside the uncertain region ToonCrafter draws freely from the sketch. Uncertain region = soft(U > 0.0293) from the stage-1 cache, max-pooled to the
8x latent grid (any uncertain pixel frees the whole latent cell).
Settings otherwise as `toon_sketch.py` (section 83/85): 512x320, empty prompt, 50 DDIM steps, guidance 7.5, eta 1, fs 10, control scale 0.6, arm
a2s_clean (Anime2Sketch of the true middle frame on control frame 8), frame 8 compared.
Arms: free (no anchor: the frozen pipeline's generator), anc_s1 (anchored to AMT scale 1), anc_blend (anchored to AMT + half-scale blend).
--half casts the large sub-networks to float16 so the model fits in 16 GB (the team's runs were float32 under autocast); noise-schedule buffers stay
float32. Writes OUT/<name>/<arm>.png (seed 123) or <arm>_s<seed>.png (other seeds, the naming `toon_composite.py --samples` reads) and gt.png at
the crop. --split test (section 93b) reads test_2k_540p exactly as `toon_sketch.py` does; with --names and --cache_prefix cache_test2_ it uses the
test-set-2 caches of `amt_scale_blend_crop.py`.
usage (from the ToonCrafter checkout, ToonCrafter venv):
  python -W ignore PATH/TO/rtx4900/scripts/diagnostics/toon_anchor.py D:/datasets/atd12k --cache_dir TRIAL --repo PATH/TO/rtx4900 --a2s PATH/TO/Anime2Sketch --out TRIAL/toon --half
"""
import argparse
import functools
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

T_FROZEN = 0.0293
KER = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
ARMS = ("free", "anc_s1", "anc_blend")
DEBUG = os.environ.get("TOON_ANCHOR_DEBUG") == "1"
TEST = os.environ.get("TOON_ANCHOR_TEST", "")


def soft(binary):  # same dilation + feathering as toon_composite.py
    return np.clip(cv2.GaussianBlur(cv2.dilate(binary.astype(np.uint8), KER).astype(np.float32), (0, 0), 3), 0, 1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("--cache_dir", required=True, help="stage-1 folder: names.json, cache_s1.npz, cache_blend.npz")
    p.add_argument("--repo", required=True)
    p.add_argument("--a2s", required=True, help="folder with Anime2Sketch's model.py and sketch_extractor.pth")
    p.add_argument("--out", required=True)
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--half", action="store_true")
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--names", default="", help="names json (default: CACHE_DIR/names.json)")
    p.add_argument("--cache_prefix", default="cache_", help="cache file prefix: cache_ (trial) or cache_test2_ (test set 2)")
    p.add_argument("--no_miopen", action="store_true", help="ROCm: use PyTorch's own convolutions instead of MIOpen (on an RX 9070 XT a MIOpen "
                   "solver recorded in its find database returned NaN in float16 for every image after the first)")
    a = p.parse_args()
    if a.no_miopen:
        torch.backends.cudnn.enabled = False
    names = json.load(open(a.names or os.path.join(a.cache_dir, "names.json")))
    if a.limit:
        names = names[: a.limit]
    caches = {k: np.load(os.path.join(a.cache_dir, f"{a.cache_prefix}{k}.npz")) for k in ("s1", "blend")}
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    sys.path.insert(0, os.path.abspath(a.repo))
    from models.frame_interp.atd12k import Atd12k, split_atd
    sys.path.insert(0, os.getcwd())
    import scripts.gradio.i2v_test_application as m
    from lvdm.models.samplers.ddim import DDIMSampler

    cap, guides, anchor = {}, {}, {}
    if DEBUG:  # per-step NaN trace
        _orig_step = DDIMSampler.p_sample_ddim

        def _dbg_step(self, x, c, t, index, **kw):
            out = _orig_step(self, x, c, t, index, **kw)
            print(f"[debug] step t={int(t[0])} index={index}: in nan {int(torch.isnan(x).sum())} | out nan {int(torch.isnan(out[0]).sum())} "
                  f"pred_x0 nan {int(torch.isnan(out[1]).sum())} | in std {float(x.nan_to_num().std()):.3f}", flush=True)
            return out
        DDIMSampler.p_sample_ddim = _dbg_step

    def sampling(model, cond, noise_shape, n_samples=1, ddim_steps=50, ddim_eta=1.0, cfg_scale=1.0, hs=None, temporal_cfg_scale=None, **kwargs):
        """Copy of scripts/evaluation/funcs.py batch_ddim_sampling; changes marked CHANGE."""
        ddim_sampler = DDIMSampler(model)
        fs = cond["fs"]
        del cond["fs"]
        timestep_spacing, guidance_rescale = ("uniform", 0.0) if noise_shape[-1] == 32 else ("uniform_trailing", 0.7)
        prompts = noise_shape[0] * [""]
        uc_emb = model.get_learned_conditioning(prompts) if model.uncond_type == "empty_seq" else torch.zeros_like(cond["c_crossattn"][0])
        if hasattr(model, "embedder"):
            uc_img = model.image_proj_model(model.embedder(torch.zeros(noise_shape[0], 3, 224, 224).to(model.device)))
            uc_emb = torch.cat([uc_emb, uc_img], dim=1)
        uc = {key: cond[key] for key in cond.keys()}
        uc.update({"c_crossattn": [uc_emb]})
        kw = dict(kwargs)
        if anchor.get("img") is not None:  # CHANGE: anchor frame 8 outside the uncertain region to AMT's frame, noised to each step
            # Encoded with a float32 CPU copy of the VAE: calling the fp16 VAE encoder on the GPU here corrupted the next U-Net step on ROCm
            # (debug tests 1 and 2: NaN from the first step even when the latent was discarded). Posterior mean, so the anchor is deterministic.
            x = torch.from_numpy(anchor["img"]).permute(2, 0, 1)[None].float() * 2 - 1
            with torch.autocast("cuda", enabled=False), torch.no_grad():
                z = (model.scale_factor * vae_cpu.encode(x).mode()).to(model.device).float()  # 1 x 4 x 40 x 64
            if DEBUG:
                print(f"[debug] AMT latent z: shape {tuple(z.shape)} dtype {z.dtype} nan {int(torch.isnan(z).sum())} inf {int(torch.isinf(z).sum())} "
                      f"min {float(z.nan_to_num().min()):.3f} max {float(z.nan_to_num().max()):.3f}", flush=True)
            x0 = torch.zeros(noise_shape, device=model.device)
            x0[:, :, 8] = z
            mk = torch.zeros(noise_shape, device=model.device)
            if TEST != "zero_keep":  # debug test 2: mask keeps nothing
                mk[:, :, 8] = torch.from_numpy(anchor["keep"]).to(model.device)
            kw.update(mask=mk, x0=x0, clean_cond=False)
        else:
            if TEST == "encode_in_free":  # debug test 1: run the encoder call, discard the result
                xx = torch.zeros(1, 3, 320, 512, device=model.device)
                _ = model.get_first_stage_encoding(model.first_stage_model.encode(xx))
            kw.update(clean_cond=True)  # unchanged behaviour
        samples, _ = ddim_sampler.sample(S=ddim_steps, conditioning=cond, batch_size=noise_shape[0], shape=noise_shape[1:], verbose=False,
                                         unconditional_guidance_scale=cfg_scale, unconditional_conditioning=uc, eta=ddim_eta,
                                         temporal_length=noise_shape[2], conditional_guidance_scale_temporal=temporal_cfg_scale, x_T=None, fs=fs,
                                         timestep_spacing=timestep_spacing, guidance_rescale=guidance_rescale, **kw)
        dec = {"ref_context": hs}
        if DEBUG:
            print(f"[debug] samples: dtype {samples.dtype} nan {int(torch.isnan(samples).sum())} inf {int(torch.isinf(samples).sum())}; "
                  f"frame 8 nan {int(torch.isnan(samples[:, :, 8]).sum())}", flush=True)
        batch_images = model.decode_first_stage(samples, **dec)
        if DEBUG:
            print(f"[debug] decoded: nan {int(torch.isnan(batch_images).sum())}", flush=True)
        index = list(range(samples.shape[2]))
        del index[1]
        del index[-2]
        mid = model.decode_first_stage(samples[:, :, index], **dec)
        c = batch_images.shape[2] // 2
        batch_images[:, :, c - 1:c + 1] = mid[:, :, c - 2:c]
        return batch_images.unsqueeze(1)  # b, samples, c, t, h, w (as the original)

    m.batch_ddim_sampling = sampling
    m.save_videos = lambda videos, path, filenames=None, fps=8: cap.__setitem__("v", videos.detach().float().cpu())
    m.extract_frames = lambda path: guides.get("frames", [])
    net = m.Image2Video(result_dir=os.path.join(out, "_tmp"), resolution="320_512")
    model = net.model_list[0]
    import copy
    vae_cpu = copy.deepcopy(model.first_stage_model).float().cpu()  # float32 CPU copy for encoding AMT's frame (see sampling())
    vae_cpu.eval()  # not chained: ToonCrafter replaces .train() on this module, so .eval() does not return the module
    # The sampler blends q_sample(x0, t) into the latent, but with dynamic rescale the sampler's latent at step t lives in x0 * scale_arr[t]
    # space (training: x = x * scale_arr[t] before noising, ddpm3d.py line 726). Scale x0 the same way before noising.
    _q = model.q_sample

    def q_scaled(x_start, t, noise=None):
        if getattr(model, "use_dynamic_rescale", False):
            x_start = x_start * model.scale_arr[t].view(-1, *([1] * (x_start.dim() - 1))).to(x_start.dtype)
        return _q(x_start, t, noise)
    model.q_sample = q_scaled
    if a.half:
        for sub in ("model", "first_stage_model", "cond_stage_model", "embedder", "image_proj_model", "control_model"):
            getattr(model, sub).half()
    model.cuda()
    model.cpu = lambda *x, **k: model  # get_image moves the model to the CPU after every call; keep it on the GPU
    if DEBUG:
        _orig_q = model.q_sample

        def _dbg_q(x_start, t, noise=None):
            r = _orig_q(x_start, t, noise)
            print(f"[debug] q_sample t={int(t[0])}: x0 nan {int(torch.isnan(x_start).sum())} -> out nan {int(torch.isnan(r).sum())} dtype {r.dtype}", flush=True)
            return r
        model.q_sample = _dbg_q

    sys.path.insert(0, os.path.abspath(a.a2s))
    from model import UnetGenerator
    a2s = UnetGenerator(3, 1, 8, 64, norm_layer=functools.partial(nn.InstanceNorm2d, affine=False, track_running_stats=False))
    a2s.load_state_dict({k.replace("module.", ""): v for k, v in torch.load(os.path.join(a.a2s, "sketch_extractor.pth"), map_location="cpu", weights_only=True).items()})
    a2s = a2s.cuda().eval()

    def a2s_sketch(img):  # as toon_sketch.py
        x = torch.from_numpy(img).permute(2, 0, 1).float()[None].cuda() / 255.0
        x = F.interpolate(x, size=(512, 1024), mode="bicubic", align_corners=False) * 2 - 1
        with torch.no_grad():
            y = (a2s(x) + 1) / 2
        return F.interpolate(y, size=img.shape[:2], mode="bilinear", align_corners=False)[0, 0].clamp(0, 1).cpu().numpy()

    if a.split == "val":
        _, val_names = split_atd(os.path.abspath(a.data), 500)
        va = Atd12k(os.path.abspath(a.data), val_names, False)
    read_rgb = lambda path: cv2.cvtColor(cv2.imread(path, cv2.IMREAD_UNCHANGED)[..., :3], cv2.COLOR_BGR2RGB)  # as toon_sketch.py
    sfx = "" if a.seed == 123 else f"_s{a.seed}"
    to8 = lambda t: (t.permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8)
    tf = transforms.Compose([transforms.Resize(320), transforms.CenterCrop((320, 512))])
    t_all = time.time()
    for k, n in enumerate(names):
        if a.split == "val":
            it = va[val_names.index(n)]
            f1, f2, f3 = to8(it["i0"]), to8(it["gt"]), to8(it["i1"])
        else:
            f1, f2, f3 = (read_rgb(os.path.join(os.path.abspath(a.data), "datasets", "test_2k_540p", n, f"frame{i}.png")) for i in (1, 2, 3))
        d = os.path.join(out, n)
        os.makedirs(d, exist_ok=True)
        gt = tf(torch.from_numpy(f2).permute(2, 0, 1).float() / 255.0)
        if not os.path.exists(os.path.join(d, "gt.png")):
            cv2.imwrite(os.path.join(d, "gt.png"), cv2.cvtColor((gt.permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR))
        sk = a2s_sketch(f2)
        blank = np.full(f1.shape, 255, np.uint8)
        frame8 = (sk[..., None] * 255 + 0.5).astype(np.uint8).repeat(3, 2)
        for arm in [x for x in ARMS if x in a.arms.split(",")]:
            path = os.path.join(d, f"{arm}{sfx}.png")
            if os.path.exists(path):
                continue
            if arm == "free":
                anchor.clear()
            else:
                key = arm.split("_")[1]
                msk = soft(caches[key][f"u_{n}"].astype(np.float32) > T_FROZEN)
                keep = 1.0 - F.max_pool2d(torch.from_numpy(msk)[None, None], 8)[0, 0].numpy()
                anchor.update(img=caches[key][f"amt_{n}"].astype(np.float32) / 255.0, keep=keep)
            guides["frames"] = [frame8 if t == 8 else blank for t in range(16)]
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            net.get_image(f1, "", steps=a.steps, cfg_scale=7.5, eta=1.0, fs=10, seed=a.seed, image2=f3, frame_guides="in-memory", control_scale=0.6)
            v = ((cap["v"][0, 0] + 1) / 2).clamp(0, 1)
            cv2.imwrite(path, cv2.cvtColor((v[:, 8].permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR))
            print(f"{arm} {k + 1}/{len(names)} {n}: {time.time() - t0:.1f}s, peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
    print(f"done in {(time.time() - t_all) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
