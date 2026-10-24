"""Figures for the 3 Nov progress talk (outside the git repository). Run with the project venv: rtx4900/.venv/Scripts/python.exe make_figures.py
Numbers come from RESEARCH_LOG.md (ATD-12K test set, 2,000 triplets). Images come from CSC490/showcase2 (ATD-12K test frames, class use only).
Palette shared with build_deck.py: navy, blue, teal, amber, grey."""
import json
import os

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SC = os.path.join(HERE, "..", "showcase2")
OUT = os.path.join(HERE, "assets")
os.makedirs(OUT, exist_ok=True)
NAVY, BLUE, TEAL, AMBER, GREY, RED = "#0B1F3A", "#2F6FED", "#12A594", "#F5A623", "#8A93A6", "#D64545"
plt.rcParams.update({"font.size": 20, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#C8CFDB", "axes.labelcolor": NAVY, "xtick.color": NAVY,
                     "ytick.color": "#5B6577", "text.color": NAVY, "figure.dpi": 150, "font.family": "DejaVu Sans", "savefig.transparent": False, "figure.facecolor": "white"})
metrics = json.load(open(os.path.join(SC, "metrics.json")))


def img(name, key):
    return cv2.cvtColor(cv2.imread(os.path.join(SC, "img", name, f"{key}.jpg")), cv2.COLOR_BGR2RGB)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


# 1. motion guidance helps (3 seeds, animation test set)
fig, ax = plt.subplots(figsize=(7.2, 5.4))
A, B = [28.025, 28.118, 27.965], [29.150, 29.138, 29.190]
for i, (v, c) in enumerate(((A, GREY), (B, BLUE))):
    ax.bar(i, np.mean(v), color=c, width=0.55, zorder=2)
    ax.scatter([i] * 3, v, color=NAVY, zorder=3, s=46)
    ax.text(i, np.mean(v) + 0.11, f"{np.mean(v):.2f}", ha="center", fontsize=24, fontweight="bold")
ax.set_xticks([0, 1]); ax.set_xticklabels(["A\nimage only", "B\n+ optical flow"], fontsize=20)
ax.set_ylim(27, 30); ax.set_ylabel("PSNR (dB)  higher is better", fontsize=17); ax.yaxis.grid(True, color="#E6EAF2", zorder=0)
ax.set_title("3 seeds each (dots)", fontsize=16, color=GREY)
save(fig, "fig_flow_helps.png")

# 2. adapting the motion estimator does not help
fig, ax = plt.subplots(figsize=(8.4, 5.4))
names = ["frozen\n(3 seeds)", "all\nunfrozen", "encoders\nonly", "heads\nonly"]
vals = [np.mean(B), 29.172, 29.193, 29.246]
ax.axhspan(np.min(B), np.max(B), color=BLUE, alpha=0.16, label="seed-to-seed range of the frozen model", zorder=1)
ax.scatter(range(4), vals, color=[BLUE, AMBER, AMBER, AMBER], s=300, zorder=3)
for i, v in enumerate(vals):
    ax.text(i, v + 0.04, f"{v:.2f}", ha="center", fontsize=19)
ax.set_xticks(range(4)); ax.set_xticklabels(names, fontsize=18)
ax.set_ylim(29.0, 29.4); ax.set_ylabel("PSNR (dB)", fontsize=17); ax.yaxis.grid(True, color="#E6EAF2", zorder=0)
ax.legend(loc="lower right", fontsize=14, frameon=False)
save(fig, "fig_flow_adapt.png")

# 3. fine-tuning a published model (AMT-S): PSNR up, LPIPS worse
fig, axs = plt.subplots(1, 2, figsize=(10, 5))
for ax, (title, a, b, fmt, better, lo, hi) in zip(axs, (("PSNR (dB)\nhigher is better", 28.88, 29.33, "{:.2f}", "up", 28.5, 29.6), ("LPIPS\nlower is better", 0.0725, 0.0838, "{:.4f}", "down", 0.06, 0.09))):
    ax.bar([0, 1], [a, b], color=[GREY, AMBER], width=0.55)
    for i, v in enumerate((a, b)):
        ax.text(i, v, fmt.format(v), ha="center", va="bottom", fontsize=21, fontweight="bold")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["published", "fine-tuned"], fontsize=19); ax.set_title(title, fontsize=19)
    ax.set_ylim(lo, hi); ax.set_yticks([]); ax.spines["left"].set_visible(False)
axs[0].text(0.5, 29.47, "better", ha="center", color=TEAL, fontsize=22, fontweight="bold")
axs[1].text(0.5, 0.0885, "worse", ha="center", color=RED, fontsize=22, fontweight="bold")
save(fig, "fig_amt_tradeoff.png")

# 4. the fix works at every size: three metrics x three sizes x (published, plain fine-tune, + LPIPS term)
data = {  # PSNR, LPIPS, line distance (Chamfer); L, G plus-LPIPS = mean of 2 seeds; S plus-LPIPS = best setting, mean of 3 seeds; plain = mean of seeds
    "S": [(28.880, 0.0725, 10.18), (29.305, 0.0846, 16.10), (29.255, 0.0584, 8.06)],
    "L": [(28.949, 0.0720, 10.65), (29.446, 0.0836, 16.24), (29.263, 0.0596, 8.79)],
    "G": [(29.066, 0.0716, 11.00), (29.537, 0.0865, 17.88), (29.409, 0.0583, 9.17)],
}
fig, axs = plt.subplots(1, 3, figsize=(15.5, 5.2))
titles = ["PSNR (dB)  higher is better", "LPIPS  lower is better", "line distance  lower is better"]
limits = [(28.5, 29.7), (0.05, 0.095), (6, 19)]
cols = [GREY, AMBER, TEAL]
for m, ax in enumerate(axs):
    for si, size in enumerate("SLG"):
        for k in range(3):
            v = data[size][k][m]
            ax.bar(si * 4 + k, v, color=cols[k], width=0.9, zorder=2)
            ax.text(si * 4 + k, v, f"{v:.2f}" if m != 1 else f"{v:.3f}", ha="center", va="bottom", fontsize=11)
    ax.set_xticks([1, 5, 9]); ax.set_xticklabels(["AMT-S", "AMT-L", "AMT-G"], fontsize=18)
    ax.set_ylim(*limits[m]); ax.set_title(titles[m], fontsize=17); ax.yaxis.grid(True, color="#E6EAF2", zorder=0)
    ax.tick_params(axis="y", labelsize=13)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=GREY, label="published"), Patch(color=AMBER, label="plain fine-tune"), Patch(color=TEAL, label="fine-tune + LPIPS term")], loc="upper center", ncol=3, frameon=False, fontsize=17, bbox_to_anchor=(0.5, 1.08))
save(fig, "fig_sizes.png")

# 5. progression to the ground truth on the hardest triplet
n = "Disney_v4_20_044383_s2"
stages = [("avg", "frame average"), ("warp", "flow warp,\nno training"), ("b_unet", "B: U-Net\n+ flow"), ("amt_a100", "AMT-S\nplain fine-tune"), ("amt_head", "AMT-S\n+ LPIPS term")]
stages = [s for s in stages if s[0] in metrics[n]]
fig, axs = plt.subplots(2, len(stages) + 1, figsize=(3.4 * (len(stages) + 1), 6.2))
axs[0, 0].imshow(img(n, "gt")); axs[0, 0].set_title("ground truth", fontsize=19)
axs[1, 0].axis("off")
for j, (k, lab) in enumerate(stages, 1):
    axs[0, j].imshow(img(n, k)); axs[0, j].set_title(f"{lab}\n{metrics[n][k]:.1f} dB", fontsize=17)
    axs[1, j].imshow(img(n, f"err_{k}"))
for ax in axs.ravel():
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
axs[1, 1].set_ylabel("error map", fontsize=17)
save(fig, "fig_progress.png")

# 6. line detail zoom (fine lines): ground truth, published, fine-tuned, fine-tuned + LPIPS (best setting)
n = "Japan_v2_1_048599_s3"
sel = {s["name"]: s for s in json.load(open(os.path.join(SC, "selection.json")))}[n]
x, y, w, h = [int(v) for v in sel["roi"]]
cx, cy, W, H = x + w // 2, y + h // 3, 110, 62
x0, y0 = min(max(cx - W // 2, 0), 960 - W), min(max(cy - H // 2, 0), 540 - H)
fig, axs = plt.subplots(1, 4, figsize=(15, 3.7))
for ax, (k, lab) in zip(axs, (("gt", "ground truth"), ("amt_a0", "published"), ("amt_a100", "plain fine-tune"), ("amt_head", "fine-tune + LPIPS"))):
    ax.imshow(cv2.resize(img(n, k)[y0:y0 + H, x0:x0 + W], (W * 4, H * 4), interpolation=cv2.INTER_NEAREST)); ax.set_title(lab, fontsize=20)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
save(fig, "fig_line_zoom.png")

# 7. picture assets for slides 2 and 3
for n, tag in (("Japan_v2_1_048599_s3", "easy"), ("Disney_v4_20_044383_s2", "hard")):
    for k in ("frame1", "gt", "frame3"):
        cv2.imwrite(os.path.join(OUT, f"{tag}_{k}.jpg"), cv2.cvtColor(img(n, k), cv2.COLOR_RGB2BGR))
cv2.imwrite(os.path.join(OUT, "hard_pred.jpg"), cv2.cvtColor(img("Disney_v4_20_044383_s2", "amt_head"), cv2.COLOR_RGB2BGR))
# 8. large motion: fine-tune + LPIPS, without and with the half-size input policy, on three hard triplets (one big win, one partial, one unchanged)
fig, axs = plt.subplots(3, 3, figsize=(12.5, 7.4))
for r, n in enumerate(("Disney_v4_12_000318_s2", "Japan_v2_1_003839_s2", "Disney_v4_20_044383_s2")):
    for c, (k, lab) in enumerate((("gt", "real frame"), ("amt_head", "our model"), ("amt_head_s05", "+ half-size for big motion"))):
        axs[r, c].imshow(img(n, k)); axs[r, c].set_xticks([]); axs[r, c].set_yticks([])
        for sp in axs[r, c].spines.values():
            sp.set_visible(False)
        if r == 0:
            axs[r, c].set_title(lab, fontsize=19)
        if c > 0:
            axs[r, c].text(0.02, 0.05, f"{metrics[n][k]:.1f} dB", transform=axs[r, c].transAxes, fontsize=17, color="white", bbox=dict(facecolor=NAVY, alpha=0.75, pad=3, edgecolor="none"))
save(fig, "fig_large_motion.png")
print("figures written to", OUT)
