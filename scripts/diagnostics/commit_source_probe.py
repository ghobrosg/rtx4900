"""Section 77 probe: quality of committed single-source candidates (mask forced to frame 0 or frame 1) against the combined output, validation."""
import os, sys
import numpy as np, torch
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, R); sys.path.insert(0, R + "/scripts/diagnostics")
from external_baselines import load_amt
from models.frame_interp.atd12k import Atd12k, split_atd
from models.frame_interp.metrics import psnr
import lpips
dev = torch.device("cuda"); amt = os.path.abspath(R + "/models/AMT")
model = load_amt(amt, "S", dev); model.load_state_dict(torch.load(R + "/runs/AMT-S_crop512/last.pth", map_location="cpu", weights_only=True)); model.eval()
sys.path.insert(0, amt)
from utils.utils import InputPadder
import networks.blocks.multi_flow as mf
lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval(); emb = torch.tensor(0.5).float().view(1, 1, 1, 1).to(dev)
_, names = split_atd("../atd12k_data", 500); ds = Atd12k("../atd12k_data", names, False)
P = {k: [] for k in ("comb", "src0", "src1")}; L = {k: [] for k in P}; E = {k: [] for k in P}
with torch.no_grad():
    for i in range(len(names)):
        s = ds[i]; i0, gt, i1 = (s[k][None].to(dev) for k in ("i0", "gt", "i1"))
        pd = InputPadder(i0.shape, 16); a0, a1 = pd.pad(i0, i1)
        for k, f in (("comb", None), ("src0", 1.0), ("src1", 0.0)):
            mf.FORCE_MASK = f
            o = pd.unpad(model(a0, a1, emb, scale_factor=1.0, eval=True)["imgt_pred"]).clamp(0, 1)
            P[k].append(psnr(o, gt, reduce=False).item()); L[k].append(lp(o * 2 - 1, gt * 2 - 1).item())
            E[k].append(((o - gt).abs().mean(1)[0]).cpu().numpy())
        mf.FORCE_MASK = None
P = {k: np.array(v) for k, v in P.items()}; L = {k: np.array(v) for k, v in L.items()}
best_img = np.maximum.reduce([P["comb"], P["src0"], P["src1"]])
# per-pixel oracle: pick the lowest-error candidate at each pixel (upper bound of any per-pixel selection)
pix = []
for i in range(len(names)):
    e = np.stack([E["comb"][i], E["src0"][i], E["src1"][i]]).min(0)
    pix.append(10 * np.log10(1.0 / max((e ** 2).mean(), 1e-10)))
print(f"validation 500: combined PSNR {P['comb'].mean():.3f} LPIPS {L['comb'].mean():.4f} | from frame 0 only {P['src0'].mean():.3f} / {L['src0'].mean():.4f} | from frame 1 only {P['src1'].mean():.3f} / {L['src1'].mean():.4f}")
print(f"ORACLE per image best of 3: {best_img.mean():.3f} ({best_img.mean() - P['comb'].mean():+.3f}); share of triplets where a single-source candidate beats combined: {(np.maximum(P['src0'], P['src1']) > P['comb']).mean():.3f}")
print(f"ORACLE per pixel (approx, L1-based pick, MSE of picked error): {np.mean(pix):.3f}")
