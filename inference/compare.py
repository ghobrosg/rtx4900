"""Evaluate two checkpoints (normally Model A vs Model B) on Vimeo-90K and write
a visual HTML report.

  python inference/compare.py --a runs/A/best.pth --b runs/B/best.pth \
      --vimeo_root /path/to/vimeo_triplet --cache /path/to/flows

Outputs (in --out, default inference/results/compare_<timestamp>/):
  report.html      self-contained report: tables, charts, example predictions
  per_sample.csv   every metric for every triplet, for your own analysis
  summary.json     headline numbers
  figures/         the charts and example grids as PNGs

Two training-free baselines are also scored, so the numbers have a floor:
"Average" (0.5*(I0+I1)) and "Warp blend" (mean of the two midpoint splats that
Model B receives as input). Paired statistics are always reported as --b minus --a.
"""
import argparse
import base64
import csv
import datetime
import html
import io
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from common import build_input, flow_to_rgb, flows, load_generator, load_searaft, pick_device, run_dir, sync, to_rgb_np
from models.frame_interp.metrics import psnr, ssim
from models.frame_interp.splatting import backwarp, midpoint_images
from models.frame_interp.vimeo90k import flow_path, load_rgb, read_list, split_ids

BASELINES = ["Warp blend", "Average"]
METRICS = [("psnr", "PSNR (dB)", True), ("ssim", "SSIM", True), ("lpips", "LPIPS", False)]  # (key, name, higher is better)


# ---------------------------------------------------------------- data

class Triplets(Dataset):
    """Vimeo-90K triplets; adds cached flows [F01, F10] when a cache is given."""

    def __init__(self, root, ids, cache=None):
        self.root, self.ids, self.cache = root, ids, cache

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        tid = self.ids[i]
        d = os.path.join(self.root, "sequences", tid)
        i0, gt, i1 = (load_rgb(os.path.join(d, f"im{k}.png")) for k in (1, 2, 3))
        s = dict(i0=i0, gt=gt, i1=i1, idx=i)
        if self.cache:
            fl = torch.from_numpy(np.load(flow_path(self.cache, tid)).astype(np.float32))
            s["f01"], s["f10"] = fl[:2], fl[2:]
        return s


def get_flows(s, raft, i0, i1):
    if "f01" in s:
        return s["f01"].to(i0.device), s["f10"].to(i0.device)
    return flows(raft, i0, i1)


def occlusion_fraction(f01, f10):
    """Share of I0 pixels failing the forward-backward flow check (Sundaram et
    al. 2010): likely occluded or unreliable motion."""
    f10w = backwarp(f10, f01)
    diff = (f01 + f10w).pow(2).sum(1)
    mag = f01.pow(2).sum(1) + f10w.pow(2).sum(1)
    return (diff > 0.01 * mag + 0.5).float().flatten(1).mean(1)


def predict_all(models, i0, i1, f01, f10):
    w0, w1 = midpoint_images(i0, i1, f01, f10)
    # a Model C generator has its own (fine-tuned) flow network and ignores the shared/cached flows
    own = lambda net: flows(net.__dict__["raft"], i0, i1) if net.__dict__.get("raft") is not None else (f01, f10)
    preds = {label: net(build_input(mt, i0, i1, *own(net), net.flow_scale)).clamp(0, 1) for label, (net, mt) in models.items()}
    preds["Warp blend"] = 0.5 * (w0 + w1)
    preds["Average"] = 0.5 * (i0 + i1)
    return preds


# ---------------------------------------------------------------- scoring

@torch.no_grad()
def score(models, raft, loader, dev, lp):
    rows = []
    ids = loader.dataset.ids
    for s in tqdm(loader, desc="evaluating"):
        i0, gt, i1 = (s[k].to(dev) for k in ("i0", "gt", "i1"))
        f01, f10 = get_flows(s, raft, i0, i1)
        preds = predict_all(models, i0, i1, f01, f10)
        cols = {"motion_px": f01.norm(dim=1).flatten(1).mean(1), "occluded": occlusion_fraction(f01, f10)}
        for name, p in preds.items():
            cols[f"{name}_psnr"] = psnr(p, gt, reduce=False)
            cols[f"{name}_ssim"] = ssim(p, gt, reduce=False)
            if lp is not None:
                cols[f"{name}_lpips"] = lp(p * 2 - 1, gt * 2 - 1).flatten()
        cols = {k: v.float().cpu().tolist() for k, v in cols.items()}
        for j, idx in enumerate(s["idx"].tolist()):
            rows.append({"id": ids[idx], "idx": idx, **{k: v[j] for k, v in cols.items()}})
    return rows


def bootstrap_ci(x, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    means = np.empty(n)
    for s in range(0, n, 500):
        k = min(500, n - s)
        means[s : s + k] = x[rng.integers(0, len(x), (k, len(x)))].mean(1)
    return np.percentile(means, [2.5, 97.5])


def paired(a, b, higher_better):
    """Stats for b - a over the same samples."""
    from scipy.stats import wilcoxon
    d = b - a
    lo, hi = bootstrap_ci(d)
    try:
        p = float(wilcoxon(d).pvalue)
    except ValueError:  # all differences zero, or too few samples
        p = float("nan")
    return dict(mean=float(d.mean()), ci=[float(lo), float(hi)], p=p,
                win=float(np.mean(d > 0) if higher_better else np.mean(d < 0)),
                tie=float(np.mean(d == 0)))


def by_bins(feature, col, methods, la, lb, nb=4, unit=""):
    edges = np.quantile(feature, np.linspace(0, 1, nb + 1))
    which = np.searchsorted(edges[1:-1], feature, side="right")
    out = []
    for k in range(nb):
        m = which == k
        if m.sum() < 2:
            continue
        d = col(lb, "psnr")[m] - col(la, "psnr")[m]
        lo, hi = bootstrap_ci(d)
        out.append(dict(label=f"Q{k + 1}: {edges[k]:.3g}–{edges[k + 1]:.3g}{unit}", n=int(m.sum()),
                        psnr={mt: float(col(mt, "psnr")[m].mean()) for mt in methods},
                        delta=float(d.mean()), ci=[float(lo), float(hi)], win=float(np.mean(d > 0))))
    return out


# ---------------------------------------------------------------- timing

@torch.no_grad()
def benchmark(models, raft, dev, iters, H=256, W=448):
    """Batch-1 latency at Vimeo resolution, and peak extra memory (CUDA only)."""
    x0, x1 = torch.rand(1, 3, H, W, device=dev), torch.rand(1, 3, H, W, device=dev)
    f01, f10 = flows(raft, x0, x1)

    def ms(fn):
        for _ in range(3):
            fn()
        sync(dev)
        t = time.perf_counter()
        for _ in range(iters):
            fn()
        sync(dev)
        return (time.perf_counter() - t) / iters * 1000

    def peak_mb(fn):
        if dev.type != "cuda":
            return None
        torch.cuda.empty_cache()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        fn()
        sync(dev)
        return (torch.cuda.max_memory_allocated() - base) / 2 ** 20

    parts = {"SEA-RAFT (both flows)": ms(lambda: flows(raft, x0, x1)),
             "Forward splatting": ms(lambda: midpoint_images(x0, x1, f01, f10))}
    res = {"device": str(dev), "resolution": f"{W}x{H}", "components_ms": parts, "models": {}}
    for label, (net, mt) in models.items():
        unet = ms(lambda: net(build_input(mt, x0, x1, f01, f10, net.flow_scale)))  # for B this includes splatting
        if mt == "B":
            own = net.__dict__.get("raft")  # a Model C generator is timed with its own flow network, not the shared one
            full = lambda: net(build_input(mt, x0, x1, *flows(own or raft, x0, x1), net.flow_scale))
            total = unet + (ms(lambda: flows(own, x0, x1)) if own is not None else parts["SEA-RAFT (both flows)"])
        else:
            full = lambda: net(build_input(mt, x0, x1, None, None))
            total = unet
        res["models"][label] = dict(type=mt, params_m=sum(p.numel() for p in net.parameters()) / 1e6,
                                    generator_ms=unet, end_to_end_ms=total, fps=1000 / total,
                                    peak_mb=peak_mb(full))
    res["searaft_params_m"] = sum(p.numel() for p in raft.parameters()) / 1e6
    return res


# ---------------------------------------------------------------- figures

def fig_to_b64(fig, path):
    fig.savefig(path, dpi=110, bbox_inches="tight")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def fig_box(col, methods, colors):
    fig, ax = plt.subplots(figsize=(7, 3.4))
    bp = ax.boxplot([col(m, "psnr") for m in methods], showfliers=False, patch_artist=True, widths=0.55)
    for patch, m in zip(bp["boxes"], methods):
        patch.set_facecolor(colors[m])
        patch.set_alpha(0.75)
    ax.set_xticks(range(1, len(methods) + 1), methods)
    ax.set_ylabel("PSNR per triplet (dB)")
    ax.set_title("Distribution of per-triplet PSNR (whiskers 1.5 IQR, outliers hidden)")
    ax.grid(axis="y", alpha=0.3)
    return fig


def fig_delta_hist(d, la, lb):
    fig, ax = plt.subplots(figsize=(7, 3.4))
    lo, hi = np.percentile(d, [0.5, 99.5])
    ax.hist(np.clip(d, lo, hi), bins=60, color="#DD8452", alpha=0.85)
    ax.axvline(0, color="k", lw=1)
    ax.axvline(d.mean(), color="#4C72B0", lw=2, ls="--", label=f"mean {d.mean():+.2f} dB")
    ax.set_xlabel(f"PSNR({lb}) − PSNR({la})  (dB)   ← {la} better | {lb} better →")
    ax.set_ylabel("triplets")
    ax.set_title("Per-triplet PSNR gain")
    ax.legend()
    return fig


def fig_scatter(x, d, xlabel, la, lb, log=True):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    xs = np.maximum(x, 1e-3) if log else x
    ax.scatter(xs, d, s=4, alpha=0.25, color="#DD8452", linewidths=0)
    edges = np.quantile(xs, np.linspace(0, 1, 11))
    which = np.clip(np.searchsorted(edges[1:-1], xs, side="right"), 0, 9)
    cx = [np.median(xs[which == k]) for k in range(10) if (which == k).any()]
    cy = [d[which == k].mean() for k in range(10) if (which == k).any()]
    ax.plot(cx, cy, "o-", color="k", lw=2, ms=4, label="mean per decile")
    ax.axhline(0, color="k", lw=0.8)
    if log:
        ax.set_xscale("log")
    lo, hi = np.percentile(d, [1, 99])
    ax.set_ylim(lo - 0.5, hi + 0.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(f"PSNR {lb} − {la} (dB)")
    ax.legend(loc="upper left")
    return fig


def fig_bins(bins, methods, colors, xlabel):
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    x = np.arange(len(bins))
    w = 0.8 / len(methods)
    allv = []
    for k, m in enumerate(methods):
        v = [b["psnr"][m] for b in bins]
        allv += v
        ax.bar(x + (k - (len(methods) - 1) / 2) * w, v, w, label=m, color=colors[m])
    ax.set_xticks(x, [b["label"] for b in bins], fontsize=8)
    ax.set_ylim(min(allv) - 1.5, max(allv) + 0.8)
    ax.set_ylabel("mean PSNR (dB)")
    ax.set_xlabel(xlabel)
    ax.legend(fontsize=8, ncol=len(methods))
    ax.grid(axis="y", alpha=0.3)
    return fig


@torch.no_grad()
def fig_examples(indices, ds, models, raft, dev, rows, la, lb):
    cols = ["I0", "I1", "Ground truth", la, lb, f"|error| {la}", f"|error| {lb}", "Flow I0→I1"]
    fig, axes = plt.subplots(len(indices), len(cols), figsize=(2.3 * len(cols), 1.5 * len(indices) + 0.5),
                             squeeze=False)
    for r, i in enumerate(indices):
        s = ds[i]
        i0, gt, i1 = (s[k][None].to(dev) for k in ("i0", "gt", "i1"))
        f01, f10 = get_flows({k: v[None] for k, v in s.items() if k in ("f01", "f10")}, raft, i0, i1)
        preds = predict_all(models, i0, i1, f01, f10)
        ea, eb = ((preds[m] - gt).abs().mean(1)[0].cpu().numpy() for m in (la, lb))
        panels = [to_rgb_np(i0[0]), to_rgb_np(i1[0]), to_rgb_np(gt[0]), to_rgb_np(preds[la][0]),
                  to_rgb_np(preds[lb][0]), ea, eb, flow_to_rgb(f01[0])]
        row = rows[i]
        for c, p in enumerate(panels):
            ax = axes[r][c]
            if p.ndim == 2:
                ax.imshow(p, cmap="inferno", vmin=0, vmax=0.25)
            else:
                ax.imshow(p)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(cols[c], fontsize=9)
        axes[r][3].set_xlabel(f"{row[la + '_psnr']:.2f} dB", fontsize=8)
        axes[r][4].set_xlabel(f"{row[lb + '_psnr']:.2f} dB", fontsize=8)
        axes[r][0].set_ylabel(f"{row['id']}\nΔ {row[lb + '_psnr'] - row[la + '_psnr']:+.2f} dB\n"
                              f"motion {row['motion_px']:.1f}px", fontsize=7)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- report

CSS = """
:root{--fg:#1d2330;--muted:#5d6678;--line:#e3e6ec;--bg:#fff;--soft:#f6f7f9;--good:#1a7f37;--bad:#b42318}
body{font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;color:var(--fg);background:var(--bg);margin:0}
main{max-width:1180px;margin:0 auto;padding:32px 20px 64px}
h1{font-size:26px;margin:0 0 4px} h2{font-size:20px;margin:40px 0 8px;padding-top:16px;border-top:1px solid var(--line)}
h3{font-size:16px;margin:24px 0 6px} p.lead{color:var(--muted);margin:0 0 20px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:16px 0}
.card{background:var(--soft);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.card .k{font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}
.card .v{font-size:24px;font-weight:600;font-variant-numeric:tabular-nums} .card .s{font-size:12px;color:var(--muted)}
.wrap{overflow-x:auto} table{border-collapse:collapse;font-variant-numeric:tabular-nums;margin:8px 0;min-width:520px}
th,td{padding:6px 12px;border-bottom:1px solid var(--line);text-align:right} th:first-child,td:first-child{text-align:left}
th{font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:.03em;font-weight:600}
td.best{font-weight:700} .good{color:var(--good)} .bad{color:var(--bad)} .muted{color:var(--muted)}
img{max-width:100%;border:1px solid var(--line);border-radius:6px;margin:6px 0}
code{background:var(--soft);padding:1px 5px;border-radius:4px;font-size:13px}
ul.notes{color:var(--muted);font-size:14px}
"""


def fmt_p(p):
    return "n/a" if p != p else ("&lt; 0.001" if p < 1e-3 else f"{p:.3f}")


def fmt_ci(ci, nd=3):
    return f"[{ci[0]:+.{nd}f}, {ci[1]:+.{nd}f}]"


def verdict(st, higher_better):
    lo, hi = st["ci"]
    if lo > 0 or hi < 0:
        better = (lo > 0) == higher_better
        return ("good", "better") if better else ("bad", "worse")
    return ("muted", "no clear difference")


def render_html(ctx):
    e = html.escape
    la, lb, methods, metrics = ctx["la"], ctx["lb"], ctx["methods"], ctx["metrics"]
    img = lambda key: f'<img src="data:image/png;base64,{ctx["figs"][key]}" alt="{e(key)}">'
    h = ['<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
         f"<title>{e(la)} vs {e(lb)}</title><style>{CSS}</style><main>"]
    h.append(f"<h1>Frame interpolation: {e(la)} vs {e(lb)}</h1>")
    h.append(f'<p class="lead">{ctx["n"]} Vimeo-90K {e(ctx["split"])} triplets · flows {e(ctx["flow_src"])} · '
             f'{e(ctx["device"])} · {e(ctx["date"])}</p>')

    # headline cards
    pp = ctx["paired"]["psnr"]
    cls, word = verdict(pp, True)
    h.append('<div class="cards">')
    for m in (la, lb):
        h.append(f'<div class="card"><div class="k">{e(m)} PSNR</div><div class="v">{ctx["summary"][m]["psnr"]["mean"]:.2f} dB</div>'
                 f'<div class="s">SSIM {ctx["summary"][m]["ssim"]["mean"]:.4f}</div></div>')
    h.append(f'<div class="card"><div class="k">{e(lb)} − {e(la)}</div><div class="v {cls}">{pp["mean"]:+.3f} dB</div>'
             f'<div class="s">95% CI {fmt_ci(pp["ci"])} · {word}</div></div>')
    h.append(f'<div class="card"><div class="k">{e(lb)} wins</div><div class="v">{pp["win"] * 100:.1f}%</div>'
             f'<div class="s">of triplets on PSNR</div></div></div>')

    # overall table
    h.append("<h2>Overall quality</h2>")
    h.append("<p>Mean ± std over all triplets. Best value per column in bold. Baselines need no training: "
             "<b>Average</b> blends the two inputs; <b>Warp blend</b> averages the two flow-warped midpoint images "
             f"that {e(lb if ctx['types'][lb] == 'B' else la)} also receives as input.</p>")
    h.append('<div class="wrap"><table><tr><th>Method</th>')
    for k, name, hb in metrics:
        h.append(f"<th>{name} {'↑' if hb else '↓'}</th>")
    h.append("<th>Median PSNR</th></tr>")
    for m in methods:
        h.append(f"<tr><td>{e(m)}</td>")
        for k, name, hb in metrics:
            vals = [ctx["summary"][x][k]["mean"] for x in methods]
            best = max(vals) if hb else min(vals)
            st = ctx["summary"][m][k]
            nd = 2 if k == "psnr" else 4
            h.append(f'<td class="{"best" if st["mean"] == best else ""}">{st["mean"]:.{nd}f} ± {st["std"]:.{nd}f}</td>')
        h.append(f'<td>{ctx["summary"][m]["psnr"]["median"]:.2f}</td></tr>')
    h.append("</table></div>")
    h.append(img("box"))

    # paired table
    h.append(f"<h2>Paired comparison: {e(lb)} − {e(la)}</h2>")
    h.append("<p>Both models are scored on the same triplets, so differences are computed per triplet. "
             "The 95% CI is a bootstrap over triplets; the p-value is a Wilcoxon signed-rank test. "
             "A CI that excludes 0 means the difference is unlikely to be noise.</p>")
    h.append('<div class="wrap"><table><tr><th>Metric</th><th>Mean Δ</th><th>95% CI</th>'
             f'<th>{e(lb)} better on</th><th>p-value</th><th>Verdict</th></tr>')
    for k, name, hb in metrics:
        st = ctx["paired"][k]
        nd = 3 if k == "psnr" else 4
        c, w = verdict(st, hb)
        h.append(f'<tr><td>{name} {"↑" if hb else "↓"}</td><td class="{c}">{st["mean"]:+.{nd}f}</td>'
                 f'<td>{fmt_ci(st["ci"], nd)}</td><td>{st["win"] * 100:.1f}%</td><td>{fmt_p(st["p"])}</td>'
                 f'<td class="{c}">{e(lb)} {w}</td></tr>')
    h.append("</table></div>")
    h.append(img("delta_hist"))

    # where motion helps
    h.append("<h2>When does motion help?</h2>")
    h.append("<p>Triplets are split into quartiles by mean flow magnitude (SEA-RAFT, I0→I1) and by the share of "
             "pixels that fail a forward–backward flow consistency check, a proxy for occlusion and unreliable "
             "motion. Rows show where the gap between the models opens or closes.</p>")
    for key, title, xl in (("motion", "By motion magnitude", "mean |F01| (pixels)"),
                           ("occ", "By occluded / inconsistent share", "fraction of pixels failing F-B check")):
        h.append(f"<h3>{title}</h3>")
        h.append(f'<div class="wrap"><table><tr><th>Bin</th><th>n</th>'
                 + "".join(f"<th>{e(m)}</th>" for m in methods)
                 + f"<th>Δ {e(lb)}−{e(la)}</th><th>95% CI</th><th>{e(lb)} wins</th></tr>")
        for b in ctx["bins"][key]:
            c = "good" if b["ci"][0] > 0 else "bad" if b["ci"][1] < 0 else "muted"
            h.append(f'<tr><td>{e(b["label"])}</td><td>{b["n"]}</td>'
                     + "".join(f'<td>{b["psnr"][m]:.2f}</td>' for m in methods)
                     + f'<td class="{c}">{b["delta"]:+.3f}</td><td>{fmt_ci(b["ci"])}</td><td>{b["win"] * 100:.1f}%</td></tr>')
        h.append("</table></div>")
        h.append(img(f"bins_{key}"))
        h.append(img(f"scatter_{key}"))

    # examples
    h.append("<h2>Examples</h2>")
    h.append("<p>Error maps show mean absolute RGB error (black = 0, bright ≥ 0.25). Flow uses the standard "
             "colour wheel: hue is direction, saturation is speed (normalised per image).</p>")
    for key, title in ctx["example_titles"]:
        h.append(f"<h3>{e(title)}</h3>{img('ex_' + key)}")

    # cost
    b = ctx.get("bench")
    if b:
        h.append("<h2>Cost</h2>")
        h.append(f'<p>Batch size 1 at {b["resolution"]} on {e(b["device"])}, averaged over {ctx["bench_iters"]} runs '
                 "after warm-up. End-to-end for a flow-guided model includes SEA-RAFT. "
                 "Peak memory is the extra GPU memory during one prediction (CUDA only).</p>")
        h.append('<div class="wrap"><table><tr><th>Model</th><th>Type</th><th>Generator params</th>'
                 "<th>Generator ms</th><th>End-to-end ms</th><th>FPS</th><th>Peak extra memory</th></tr>")
        for m, r in b["models"].items():
            mem = "n/a" if r["peak_mb"] is None else f'{r["peak_mb"]:.0f} MB'
            h.append(f'<tr><td>{e(m)}</td><td>{r["type"]}</td><td>{r["params_m"]:.2f} M</td><td>{r["generator_ms"]:.1f}</td>'
                     f'<td>{r["end_to_end_ms"]:.1f}</td><td>{r["fps"]:.1f}</td><td>{mem}</td></tr>')
        h.append("</table></div><h3>Components</h3><div class=\"wrap\"><table><tr><th>Stage</th><th>ms</th></tr>")
        for k, v in b["components_ms"].items():
            h.append(f"<tr><td>{e(k)}</td><td>{v:.1f}</td></tr>")
        h.append(f'<tr><td class="muted">SEA-RAFT params</td><td class="muted">{b["searaft_params_m"]:.2f} M</td></tr>')
        h.append("</table></div>")

    # notes
    h.append("<h2>Setup</h2><ul class=\"notes\">")
    for m in (la, lb):
        h.append(f"<li>{e(m)}: <code>{e(ctx['ckpts'][m])}</code> (Model {ctx['types'][m]})</li>")
    h.append(f"<li>Data: <code>{e(ctx['vimeo_root'])}</code>, split <b>{e(ctx['split'])}</b>, {ctx['n']} triplets"
             f"{' (evenly spaced subset)' if ctx['limited'] else ''}.</li>")
    h.append("<li>PSNR on RGB in [0,1]. SSIM: 11×11 Gaussian window (σ 1.5) on RGB, no border padding. "
             + ("LPIPS: AlexNet (lpips package)." if "lpips" in [k for k, _, _ in metrics] else "LPIPS skipped (pip install lpips).")
             + " Identical settings for every method.</li>")
    h.append("<li>Full per-triplet numbers are in <code>per_sample.csv</code> next to this report.</li></ul></main>")
    return "\n".join(h)


# ---------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a", required=True, help="first checkpoint (usually runs/A/best.pth)")
    p.add_argument("--b", required=True, help="second checkpoint (usually runs/B/best.pth)")
    p.add_argument("--labels", nargs=2, help="display names (default: 'Model A', 'Model B')")
    p.add_argument("--vimeo_root", required=True)
    p.add_argument("--cache", help="flow cache from cache_flows.py; omit to compute flows live with SEA-RAFT")
    p.add_argument("--split", choices=["test", "val"], default="test")
    p.add_argument("--n_val", type=int, default=2000, help="must match train_generator.py")
    p.add_argument("--limit", type=int, default=0, help="evaluate an evenly spaced subset of N triplets")
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="auto")
    p.add_argument("--n_examples", type=int, default=3, help="rows per example category")
    p.add_argument("--no_lpips", action="store_true")
    p.add_argument("--no_bench", action="store_true")
    p.add_argument("--bench_iters", type=int, default=30)
    p.add_argument("--out", default=None)
    a = p.parse_args()

    dev = pick_device(a.device)
    out = a.out or run_dir("compare")
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)

    # models
    loaded = [load_generator(c, dev) for c in (a.a, a.b)]
    labels = a.labels or [f"Model {mt}" + (f" (flow/{net.flow_scale:g})" if mt == "B" and net.flow_scale != 1 else "")
                          + (" + tuned SEA-RAFT" if net.__dict__.get("raft") is not None else "")
                          for net, mt in loaded]
    if labels[0] == labels[1]:
        labels = [f"{labels[0]} (1)", f"{labels[1]} (2)"]
    la, lb = labels
    models = {la: loaded[0], lb: loaded[1]}
    methods = [la, lb] + BASELINES
    colors = {la: "#4C72B0", lb: "#DD8452", "Warp blend": "#8C8C8C", "Average": "#C9C9C9"}

    # data
    ids = read_list(a.vimeo_root, "tri_testlist.txt") if a.split == "test" else split_ids(a.vimeo_root, a.n_val)[1]
    if a.limit and a.limit < len(ids):
        ids = ids[:: len(ids) // a.limit][: a.limit]
    if a.cache:
        missing = [t for t in ids if not os.path.exists(flow_path(a.cache, t))]
        if missing:
            p.error(f"{len(missing)} of {len(ids)} triplets have no cached flow (e.g. {missing[0]}). "
                    "Run cache_flows.py on this split, or drop --cache to compute flows live.")
    ds = Triplets(a.vimeo_root, ids, a.cache)
    loader = DataLoader(ds, a.bs, num_workers=a.workers)

    raft = load_searaft(dev) if (not a.cache or not a.no_bench) else None
    lp = None
    if not a.no_lpips:
        try:
            import lpips
            lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
        except ImportError:
            print("lpips not installed (pip install lpips) - skipping LPIPS")
    metrics = [m for m in METRICS if m[0] != "lpips" or lp is not None]

    print(f"{la} vs {lb} on {len(ids)} {a.split} triplets, device {dev}")
    rows = score(models, raft, loader, dev, lp)
    col = lambda m, k: np.array([r[f"{m}_{k}"] for r in rows])

    summary = {m: {k: dict(mean=float(col(m, k).mean()), std=float(col(m, k).std()), median=float(np.median(col(m, k))))
                   for k, _, _ in metrics} for m in methods}
    paired_st = {k: paired(col(la, k), col(lb, k), hb) for k, _, hb in metrics}
    motion = np.array([r["motion_px"] for r in rows])
    occ = np.array([r["occluded"] for r in rows])
    bins = {"motion": by_bins(motion, col, methods, la, lb, unit=" px"),
            "occ": by_bins(occ, col, methods, la, lb)}

    figs_dir = os.path.join(out, "figures")
    d = col(lb, "psnr") - col(la, "psnr")
    figs = {"box": fig_to_b64(fig_box(col, methods, colors), os.path.join(figs_dir, "psnr_box.png")),
            "delta_hist": fig_to_b64(fig_delta_hist(d, la, lb), os.path.join(figs_dir, "delta_hist.png")),
            "bins_motion": fig_to_b64(fig_bins(bins["motion"], methods, colors, "motion quartile (mean |F01|)"),
                                      os.path.join(figs_dir, "psnr_by_motion.png")),
            "bins_occ": fig_to_b64(fig_bins(bins["occ"], methods, colors, "occlusion quartile"),
                                   os.path.join(figs_dir, "psnr_by_occlusion.png")),
            "scatter_motion": fig_to_b64(fig_scatter(motion, d, "mean |F01| (pixels, log scale)", la, lb),
                                         os.path.join(figs_dir, "gain_vs_motion.png")),
            "scatter_occ": fig_to_b64(fig_scatter(occ, d, "fraction of pixels failing F-B check", la, lb, log=False),
                                      os.path.join(figs_dir, "gain_vs_occlusion.png"))}

    # example grids
    k = max(1, min(a.n_examples, len(rows)))
    order = np.argsort(d)
    mid = len(order) // 2
    cats = [("gains", f"Largest {lb} gains over {la}", order[::-1][:k]),
            ("losses", f"Largest {lb} losses to {la}", order[:k]),
            ("typical", "Typical triplets (median gain)", order[max(0, mid - k // 2):][:k]),
            ("motion", "Largest motion", np.argsort(motion)[::-1][:k])]
    for key, _, idx in tqdm(cats, desc="example figures"):
        figs["ex_" + key] = fig_to_b64(fig_examples([int(i) for i in idx], ds, models, raft, dev, rows, la, lb),
                                       os.path.join(figs_dir, f"examples_{key}.png"))

    bench = None
    if not a.no_bench:
        print("benchmarking...")
        bench = benchmark(models, raft, dev, a.bench_iters)

    # write outputs
    with open(os.path.join(out, "per_sample.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(dict(labels=[la, lb], ckpts=[a.a, a.b], split=a.split, n=len(rows), summary=summary,
                       paired_b_minus_a=paired_st, bins=bins, bench=bench), f, indent=2)
    ctx = dict(la=la, lb=lb, methods=methods, metrics=metrics, figs=figs, n=len(rows), split=a.split,
               flow_src="cached" if a.cache else "computed live", device=str(dev),
               date=datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), summary=summary, paired=paired_st,
               bins=bins, example_titles=[(c[0], c[1]) for c in cats], bench=bench, bench_iters=a.bench_iters,
               ckpts={la: a.a, lb: a.b}, types={la: loaded[0][1], lb: loaded[1][1]},
               vimeo_root=a.vimeo_root, limited=bool(a.limit))
    with open(os.path.join(out, "report.html"), "w", encoding="utf-8") as f:
        f.write(render_html(ctx))

    print(f"\n{la}: {summary[la]['psnr']['mean']:.2f} dB   {lb}: {summary[lb]['psnr']['mean']:.2f} dB   "
          f"B-A {paired_st['psnr']['mean']:+.3f} dB {fmt_ci(paired_st['psnr']['ci'])}")
    print(f"report: {os.path.join(out, 'report.html')}")


if __name__ == "__main__":
    main()
