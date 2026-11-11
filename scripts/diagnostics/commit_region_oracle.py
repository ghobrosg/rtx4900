"""Section 77 probe: oracle selection among {combined, frame-0-only, frame-1-only} per region (validation). Regions: (a) flat-colour cel regions of the combined
output (k-means colour quantisation, 16 colours, connected components; components under 64 px stay with the combined output), (b) 16x16 square blocks (control),
(c) per pixel (upper bound). The oracle uses the ground truth: it is an upper bound on what a router could reach, not a result."""
import os, sys
import cv2, numpy as np, torch
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, R); sys.path.insert(0, R + "/scripts/diagnostics")
from external_baselines import load_amt
from models.frame_interp.atd12k import Atd12k, split_atd
dev = torch.device("cuda"); amt = os.path.abspath(R + "/models/AMT")
model = load_amt(amt, "S", dev); model.load_state_dict(torch.load(R + "/runs/AMT-S_crop512/last.pth", map_location="cpu", weights_only=True)); model.eval()
sys.path.insert(0, amt)
from utils.utils import InputPadder
import networks.blocks.multi_flow as mf
emb = torch.tensor(0.5).float().view(1, 1, 1, 1).to(dev)
_, names = split_atd("../atd12k_data", 500); ds = Atd12k("../atd12k_data", names, False)
def cel_regions(img, rng=np.random.RandomState(0)):
    a = (img * 255).astype(np.float32); z = a.reshape(-1, 3)
    sub = z[rng.choice(len(z), min(20000, len(z)), replace=False)]
    _, _, cent = cv2.kmeans(sub, 16, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0), 1, cv2.KMEANS_PP_CENTERS)
    lab = ((z[:, None, :] - cent[None]) ** 2).sum(2).argmin(1).reshape(a.shape[:2])
    ids = np.zeros(lab.shape, np.int64); off = 0
    for c in range(16):
        n, cc = cv2.connectedComponents((lab == c).astype(np.uint8), connectivity=4)
        m = lab == c
        ids[m] = cc[m] + off; off += n
    sizes = np.bincount(ids.ravel())
    ids[sizes[ids] < 64] = -1
    keep = ids >= 0
    reg = np.full(ids.shape, -1, np.int64)
    reg[keep] = np.unique(ids[keep], return_inverse=True)[1]
    return reg
def oracle(err, reg):  # err [3, h, w] squared error per candidate; reg region id per pixel (-1 = keep candidate 0)
    out = err[0].copy()
    ids = reg.ravel(); ok = ids >= 0
    sums = np.stack([np.bincount(ids[ok], weights=e.ravel()[ok], minlength=ids.max() + 1) for e in err])
    pick = sums.argmin(0)
    out.ravel()[ok] = np.take_along_axis(np.stack([e.ravel()[ok] for e in err]), pick[ids[ok]][None], 0)[0]
    return out, (pick != 0).mean() if len(pick) else 0.0
ps = {k: [] for k in ("comb", "cel", "block", "pixel")}; share = []
with torch.no_grad():
    for i in range(len(names)):
        s = ds[i]; i0, gt, i1 = (s[k][None].to(dev) for k in ("i0", "gt", "i1"))
        pd = InputPadder(i0.shape, 16); a0, a1 = pd.pad(i0, i1); outs = []
        for f in (None, 1.0, 0.0):
            mf.FORCE_MASK = f
            outs.append(pd.unpad(model(a0, a1, emb, scale_factor=1.0, eval=True)["imgt_pred"]).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy())
        mf.FORCE_MASK = None
        g = gt[0].permute(1, 2, 0).cpu().numpy()
        err = np.stack([((o - g) ** 2).mean(2) for o in outs])
        P = lambda e: 10 * np.log10(1.0 / max(e.mean(), 1e-10))
        ps["comb"].append(P(err[0]))
        e_cel, sh = oracle(err, cel_regions(outs[0])); ps["cel"].append(P(e_cel)); share.append(sh)
        h, w = err.shape[1:]; blk = (np.arange(h)[:, None] // 16) * ((w + 15) // 16) + (np.arange(w)[None] // 16)
        ps["block"].append(P(oracle(err, blk)[0])); ps["pixel"].append(P(err.min(0)))
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(names)} done", flush=True)
for k, v in ps.items():
    print(f"{k:6s} PSNR {np.mean(v):.3f} ({np.mean(v) - np.mean(ps['comb']):+.3f})")
print(f"cel regions: mean share of regions where a committed candidate wins {np.mean(share):.3f}")
