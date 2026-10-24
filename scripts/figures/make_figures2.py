"""Figures for the final 3 Nov talk, version 3 (outside the git repository). Run with the project venv: rtx4900/.venv/Scripts/python.exe make_figures2.py [--gallery]
Numbers come from RESEARCH_LOG.md (ATD-12K test set, 2,000 triplets; Sakuga test triplets, 1,009) and from the per-triplet CSVs in CSC490/diag_*. The gallery needs the GPU (inference only).
Palette shared with build_deck.py."""
import csv
import json
import os
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
OUT = os.path.join(HERE, "assets")
os.makedirs(OUT, exist_ok=True)
NAVY, BLUE, TEAL, AMBER, GREY, RED = "#0B1F3A", "#2F6FED", "#12A594", "#F5A623", "#8A93A6", "#D64545"
plt.rcParams.update({"font.size": 20, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#C8CFDB", "axes.labelcolor": NAVY, "xtick.color": NAVY,
                     "ytick.color": "#5B6577", "text.color": NAVY, "figure.dpi": 150, "font.family": "DejaVu Sans", "savefig.transparent": False, "figure.facecolor": "white"})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def panel_bars(axs, data, cols, labels, fmt, ylims, titles):
    for m, ax in enumerate(axs):
        for si, grp in enumerate(data):
            for k, v in enumerate(grp[m]):
                ax.bar(si * (len(grp[m]) + 1) + k, v, color=cols[k], width=0.9, zorder=2)
                ax.text(si * (len(grp[m]) + 1) + k, v, fmt[m].format(v), ha="center", va="bottom", fontsize=11)
        ax.set_xticks([si * (len(data[0][m]) + 1) + (len(data[0][m]) - 1) / 2 for si in range(len(data))])
        ax.set_xticklabels(labels, fontsize=18)
        ax.set_ylim(*ylims[m])
        ax.set_title(titles[m], fontsize=17)
        ax.yaxis.grid(True, color="#E6EAF2", zorder=0)
        ax.tick_params(axis="y", labelsize=13)


# 1. same recipe at every size (PSNR, LPIPS, line distance): published, plain, LPIPS fine-tune (best setting; S: mean of 3 seeds, L and G: seed 0)
sizes = {"S": [(28.880, 0.0725, 10.18), (29.305, 0.0846, 16.10), (29.255, 0.0584, 8.06)],
         "L": [(28.949, 0.0720, 10.65), (29.446, 0.0836, 16.24), (29.404, 0.0576, 8.53)],
         "G": [(29.066, 0.0716, 11.00), (29.537, 0.0865, 17.88), (29.523, 0.0563, 9.02)]}
fig, axs = plt.subplots(1, 3, figsize=(15.5, 5.2))
data = [[[sizes[z][k][m] for k in range(3)] for m in range(3)] for z in "SLG"]
panel_bars(axs, data, [GREY, AMBER, TEAL], ["AMT-S", "AMT-L", "AMT-G"], ["{:.2f}", "{:.3f}", "{:.1f}"], [(28.5, 29.8), (0.05, 0.095), (6, 19)],
           ["PSNR (dB)  higher is better", "LPIPS  lower is better", "line distance  lower is better"])
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=GREY, label="published"), Patch(color=AMBER, label="plain fine-tune"), Patch(color=TEAL, label="fine-tune + perceptual term")], loc="upper center", ncol=3, frameon=False, fontsize=17, bbox_to_anchor=(0.5, 1.08))
save(fig, "fig_sizes2.png")

# 2. independent check: DISTS (a metric we did not train on) on ATD-12K and on another source (Sakuga)
atd = {"S": (0.0656, 0.0793, 0.0469), "L": (0.0654, 0.0795, 0.0472), "G": (0.0649, 0.0822, 0.0467)}
sak = {"S": (0.1241, 0.1387, 0.0911), "L": (0.1271, 0.1401, 0.0913), "G": (0.1304, 0.1458, 0.0923)}
fig, axs = plt.subplots(1, 2, figsize=(12.5, 5.4))
for ax, d, ttl, lim in ((axs[0], atd, "ATD-12K test (2,000 triplets)", (0, 0.1)), (axs[1], sak, "a second source: Sakuga (1,009 triplets)", (0, 0.17))):
    for si, z in enumerate("SLG"):
        for k in range(3):
            ax.bar(si * 4 + k, d[z][k], color=[GREY, AMBER, TEAL][k], width=0.9, zorder=2)
            ax.text(si * 4 + k, d[z][k], f"{d[z][k]:.3f}", ha="center", va="bottom", fontsize=13)
    ax.set_xticks([1, 5, 9])
    ax.set_xticklabels(["AMT-S", "AMT-L", "AMT-G"], fontsize=18)
    ax.set_ylim(*lim)
    ax.set_title(ttl, fontsize=17)
    ax.yaxis.grid(True, color="#E6EAF2", zorder=0)
    ax.tick_params(axis="y", labelsize=13)
axs[0].set_ylabel("DISTS  lower is better", fontsize=17)
fig.legend(handles=[Patch(color=GREY, label="published"), Patch(color=AMBER, label="plain fine-tune"), Patch(color=TEAL, label="fine-tune + perceptual term")], loc="upper center", ncol=3, frameon=False, fontsize=17, bbox_to_anchor=(0.5, 1.08))
save(fig, "fig_independent.png")

# 3. large motion: per-triplet policy and per-pixel blend (headline model, ATD-12K test; level 2 = hardest class)
fig, axs = plt.subplots(1, 2, figsize=(13, 5.2))
names = ["full size", "half size\nwhen motion is big", "blend by\nmotion map"]
cols = [GREY, BLUE, TEAL]
l2 = [25.91, 26.69, 26.54]
cd = [7.70, 8.34, 7.88]
for ax, v, ttl, lim, f in ((axs[0], l2, "PSNR on the hardest class (dB)", (25.0, 27.0), "{:.2f}"), (axs[1], cd, "line distance, all triplets (lower is better)", (6.5, 9.0), "{:.2f}")):
    ax.bar(range(3), v, color=cols, width=0.6, zorder=2)
    for i, x in enumerate(v):
        ax.text(i, x, f.format(x), ha="center", va="bottom", fontsize=20, fontweight="bold")
    ax.set_xticks(range(3))
    ax.set_xticklabels(names, fontsize=16)
    ax.set_ylim(*lim)
    ax.set_title(ttl, fontsize=17)
    ax.yaxis.grid(True, color="#E6EAF2", zorder=0)
save(fig, "fig_policy_blend.png")

# 4. adversarial term: headline (LPIPS) vs adversarial 0.03, mean of 3 seeds
fig, axs = plt.subplots(1, 4, figsize=(12.5, 4.6))
vals = [("PSNR (dB)\nhigher is better", 29.255, 28.915, "{:.2f}", (28.5, 29.5)), ("DISTS\nlower is better", 0.0468, 0.0424, "{:.3f}", (0.03, 0.055)),
        ("line distance\nlower is better", 8.06, 6.47, "{:.1f}", (5, 9)), ("edge F-score\nhigher is better", 0.8431, 0.8601, "{:.3f}", (0.82, 0.87))]
for ax, (ttl, a, b, f, lim) in zip(axs, vals):
    ax.bar([0, 1], [a, b], color=[TEAL, BLUE], width=0.55, zorder=2)
    for i, x in enumerate((a, b)):
        ax.text(i, x, f.format(x), ha="center", va="bottom", fontsize=17, fontweight="bold")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["perceptual\nterm", "+ adversarial\nterm"], fontsize=14)
    ax.set_ylim(*lim)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_title(ttl, fontsize=18)
save(fig, "fig_adv.png")

# 5. human check (two rating files of the same 30 pairs; a team member and a second rater): wins / ties / losses of our output
cats = [("final vs published\n(metrics predict a visible difference)", 18, 0, 0), ("final vs published\n(random triplets)", 10, 4, 6), ("sharper mode vs\nperceptual-only model", 5, 1, 8)]
fig, ax = plt.subplots(figsize=(10.5, 4.4))
for i, (lab, w, t, l) in enumerate(cats):
    tot = w + t + l
    ax.barh(i, w / tot * 100, color=TEAL, height=0.55)
    ax.barh(i, t / tot * 100, left=w / tot * 100, color=GREY, height=0.55)
    ax.barh(i, l / tot * 100, left=(w + t) / tot * 100, color=RED, height=0.55)
    for x0, n, c in ((0, w, "white"), (w / tot * 100, t, "white"), ((w + t) / tot * 100, l, "white")):
        if n:
            ax.text(x0 + n / tot * 50, i, str(n), ha="center", va="center", color=c, fontsize=20, fontweight="bold")
ax.set_yticks(range(3))
ax.set_yticklabels([c[0] for c in cats], fontsize=17)
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xlabel("share of answers (%)", fontsize=16)
fig.legend(handles=[Patch(color=TEAL, label="ours preferred"), Patch(color=GREY, label="no difference"), Patch(color=RED, label="other preferred")], loc="upper center", ncol=3, frameon=False, fontsize=15, bbox_to_anchor=(0.45, 1.06))
save(fig, "fig_human.png")

# 6. win rate per triplet: how often the fine-tune beats the published model (paired, from the per-triplet CSV of the evaluation)
rows = list(csv.reader(open(os.path.join(ROOT, "diag_eval3", "eval_atd_S.csv"))))
h = rows[0]
D = np.array([[float(x) if x not in ("", "nan") else np.nan for x in r[1:]] for r in rows[1:]])
c = {n: i for i, n in enumerate(h[1:])}
wins = {}
for q, sign in (("psnr", 1), ("lpips", -1), ("dists", -1)):
    d = sign * (D[:, c[f"head_s0|{q}"]] - D[:, c[f"published|{q}"]])
    wins[q] = float(np.nanmean(d > 0) * 100)
fig, ax = plt.subplots(figsize=(8.6, 5.0))
labs = ["PSNR", "LPIPS", "DISTS"]
v = [wins["psnr"], wins["lpips"], wins["dists"]]
ax.bar(range(3), v, color=[BLUE, TEAL, TEAL], width=0.55, zorder=2)
for i, x in enumerate(v):
    ax.text(i, x, f"{x:.0f}%", ha="center", va="bottom", fontsize=24, fontweight="bold")
ax.axhline(50, color=GREY, linestyle="--", linewidth=2)
ax.text(-0.42, 53, "coin flip", ha="left", color=GREY, fontsize=15)
ax.set_xticks(range(3))
ax.set_xticklabels(labs, fontsize=20)
ax.set_ylim(0, 100)
ax.set_ylabel("share of the 2,000 test triplets\nwhere ours beats the published model", fontsize=15)
save(fig, "fig_winrate.png")
print("win rates", {k: round(x, 1) for k, x in wins.items()})
print("charts written to", OUT)
