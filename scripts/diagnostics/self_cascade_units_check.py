"""Section 76 diagnostic: does the half-size pass's decoder3 flow agree with the full-size pass's own coarse flow (units, sign, alignment)?"""
import os, sys
import torch, torch.nn.functional as F
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, R); sys.path.insert(0, R + "/scripts/diagnostics")
from external_baselines import load_amt
from models.frame_interp.atd12k import Atd12k, split_atd
dev = torch.device("cuda")
amt = os.path.abspath(R + "/models/AMT")
model = load_amt(amt, "S", dev); model.load_state_dict(torch.load(R + "/runs/AMT-S_crop512/last.pth", map_location="cpu", weights_only=True)); model.eval()
sys.path.insert(0, amt)
from utils.utils import InputPadder
from networks.blocks.raft import BidirCorrBlock, coords_grid
emb = torch.tensor(0.5).float().view(1, 1, 1, 1).to(dev)
def flows(img0, img1, stop):
    m = torch.cat([img0, img1], 2).mean(1, keepdim=True).mean(2, keepdim=True).mean(3, keepdim=True); img0, img1 = img0 - m, img1 - m
    b, _, h, w = img0.shape; coord = coords_grid(b, h // 8, w // 8, dev)
    f0, f1 = model.feat_encoder([img0, img1]); cf = BidirCorrBlock(f0, f1, radius=model.radius, num_levels=model.corr_levels)
    e0, e1 = model.encoder(img0), model.encoder(img1)
    a, c, ft = model.decoder4(e0[3], e1[3], emb); out = {"d4_raw": (a, c)}
    corr, fl = model._corr_scale_lookup(cf, coord, a, c, emb, downsample=1); dft, dfl = model.update4(ft, fl, corr); d0, d1 = torch.chunk(dfl, 2, 1)
    a, c, ft = a + d0, c + d1, ft + dft; out["l4"] = (a, c)
    a, c, ft = model.decoder3(ft, e0[2], e1[2], a, c); corr, fl = model._corr_scale_lookup(cf, coord, a, c, emb, downsample=2); dft, dfl = model.update3(ft, fl, corr); d0, d1 = torch.chunk(dfl, 2, 1)
    out["l3"] = (a + d0, c + d1); return out
_, names = split_atd("../atd12k_data", 500); ds = Atd12k("../atd12k_data", names, False)
with torch.no_grad():
    for i in (0, 7, 50, 120, 300):
        s = ds[i]; i0, i1 = s["i0"][None].to(dev), s["i1"][None].to(dev)
        pd = InputPadder(i0.shape, 32); a0, a1 = pd.pad(i0, i1)
        full = flows(a0, a1, None)
        h0, h1 = (F.interpolate(x, scale_factor=0.5, mode="bilinear", align_corners=False, antialias=True) for x in (a0, a1))
        half = flows(h0, h1, None)
        own, raw, hf = full["l4"][0], full["d4_raw"][0], half["l3"][0]
        cos = F.cosine_similarity(own.flatten(), hf.flatten(), dim=0).item()
        print(f"triplet {i}: grid full l4 {tuple(own.shape[-2:])} half l3 {tuple(hf.shape[-2:])} | mean |flow| own l4 {own.norm(dim=1).mean():.3f}, own raw d4 {raw.norm(dim=1).mean():.3f}, half l3 {hf.norm(dim=1).mean():.3f} | ratio half/own {hf.norm(dim=1).mean() / own.norm(dim=1).mean():.3f} | cosine {cos:.3f} | mean abs diff {(own - hf).abs().mean():.3f}")
