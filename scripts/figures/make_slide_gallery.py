"""Poster gallery: many frame-interpolation examples as ready-to-use images plus one browsable HTML page.

Made for the FIRST poster (problem, data, input/output, main idea), so the page leads with problem images that need no model:
  - question strips: frame 1 | ? | frame 3 (the task), and the same with the real middle frame filled in (input -> output)
  - "average of the inputs vs the real frame" (why the naive answer gives ghosts)
  - a dataset mosaic of ATD-12K middle frames (what the data looks like)
and then, per triplet, model outputs: the published AMT-S and ours (AMT-S fine-tuned with the perceptual term + motion-map blend, t0 = 12, w = 8,
RESEARCH_LOG.md section 70) with per-triplet PSNR, an average-vs-ours-vs-real strip, a zoom on the moving region and a looping GIF.
All frames are ATD-12K test triplets: a seeded random sample per difficulty level (not hand-picked) plus named triplets from the log (labelled as picked). Inference only (about 1-2 s per triplet on a GPU). Outputs go OUTSIDE the repository: the frames are copyrighted, class use only.

Run from the repository root with the project environment:
  python scripts/figures/make_slide_gallery.py --data ../atd12k_data --out ../slide_gallery
  then zip ../slide_gallery and send it back; open index.html in a browser.
Options: --per_level 8 (random triplets per level), --seed 0, --sharper (also the adversarial-term model),
         --no_model (problem images only: no GPU, no checkpoints), --device cpu (slow but works).
Needs (unless --no_model): models/AMT (the AMT code), checkpoints/ or runs/AMT-S_lpips_m1_lr4e-5_30k/last.pth, and the published AMT-S weights
(downloaded from Hugging Face on first use).
"""
import argparse
import csv
import html
import json
import os
import sys

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, R)
sys.path.insert(0, os.path.join(R, "scripts", "diagnostics"))

# Named ATD-12K test triplets discussed in RESEARCH_LOG.md; shown in their own "picked" section so they are never mistaken for the random sample.
PICKED = [
    ("Japan_v2_1_039313_s2", "clear win: the cloud (section 67)"),
    ("Japan_v2_2_118308_s3", "clear win: searchlight beams (section 70)"),
    ("Disney_v4_12_000318_s2", "published model leaves a ghost leg (section 62)"),
    ("Disney_v4_20_044383_s2", "not solved: the falling Alice (the drawing changes shape)"),
    ("Japan_v2_1_003839_s2", "not solved: fast-moving hand (section 62)"),
]
LEVEL_NAME = {0: "easy", 1: "medium", 2: "hard"}
GREY, BLUE, GREEN, RED, PURPLE, AMBER = (90, 90, 90), (235, 111, 47), (60, 150, 40), (60, 60, 210), (160, 60, 150), (35, 165, 245)  # BGR


# ---------------------------------------------------------------- image helpers
def load_rgb(path):
    a = cv2.imread(path, cv2.IMREAD_COLOR).astype(np.float32) / 255.0
    return torch.from_numpy(cv2.cvtColor(a, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)


def to_u8(t):
    a = (t.clamp(0, 1) * 255 + 0.5).byte().permute(1, 2, 0).cpu().numpy()
    return cv2.cvtColor(a, cv2.COLOR_RGB2BGR)


def psnr(a, b):
    mse = ((a.clamp(0, 1) - b) ** 2).mean().item()
    return round(10 * np.log10(1.0 / max(mse, 1e-10)), 2)


def label(img, text, color=GREY):
    """White caption bar under an image (BGR uint8), text centred."""
    h, w = img.shape[:2]
    bh = max(36, h // 13)
    bar = np.full((bh, w, 3), 255, np.uint8)
    fs = bh / 42
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
    while tw > w - 8 and fs > 0.3:
        fs *= 0.9
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
    cv2.putText(bar, text, ((w - tw) // 2, (bh + th) // 2), cv2.FONT_HERSHEY_SIMPLEX, fs, color, 2, cv2.LINE_AA)
    img = img.copy()
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), (200, 200, 200), 1)  # thin border so white-background frames stay separated
    return np.vstack([img, bar])


def frame_box(img, color, t=6):
    out = img.copy()
    cv2.rectangle(out, (t // 2, t // 2), (out.shape[1] - t // 2 - 1, out.shape[0] - t // 2 - 1), color, t)
    return out


def question(img):
    """Blank panel with a big question mark, same size as img."""
    q = np.full_like(img, 238)
    h, w = q.shape[:2]
    fs = h / 90
    (tw, th), _ = cv2.getTextSize("?", cv2.FONT_HERSHEY_SIMPLEX, fs, 8)
    cv2.putText(q, "?", ((w - tw) // 2, (h + th) // 2), cv2.FONT_HERSHEY_SIMPLEX, fs, AMBER, 8, cv2.LINE_AA)
    return q


def hcat(imgs, gap=12):
    h = max(i.shape[0] for i in imgs)
    imgs = [np.vstack([i, np.full((h - i.shape[0], i.shape[1], 3), 255, np.uint8)]) for i in imgs]
    sep = np.full((h, gap, 3), 255, np.uint8)
    out = []
    for i, im in enumerate(imgs):
        out += ([sep] if i else []) + [im]
    return np.hstack(out)


def roi_crop(img, roi, aspect=16 / 9, min_w=240):
    """Crop around the moving region (x, y, w, h in image px), padded to a 16:9 box at least min_w wide."""
    H, W = img.shape[:2]
    x, y, w, h = roi
    cw = int(min(W, max(min_w, w * 1.3, h * 1.3 * aspect)))
    ch = int(min(H, cw / aspect))
    cx, cy = x + w / 2, y + h / 2
    x0 = int(min(max(cx - cw / 2, 0), W - cw))
    y0 = int(min(max(cy - ch / 2, 0), H - ch))
    return img[y0:y0 + ch, x0:x0 + cw]


def mosaic(tiles, cols, tw=320):
    """Grid of thumbnails (BGR uint8), each resized to tw wide and cropped to 16:9."""
    th = tw * 9 // 16
    ts = []
    for t in tiles:
        h, w = t.shape[:2]
        s = max(tw / w, th / h)
        r = cv2.resize(t, (int(w * s + 0.5), int(h * s + 0.5)), interpolation=cv2.INTER_AREA)
        y0, x0 = (r.shape[0] - th) // 2, (r.shape[1] - tw) // 2
        ts.append(r[y0:y0 + th, x0:x0 + tw])
    while len(ts) % cols:
        ts.append(np.full((th, tw, 3), 255, np.uint8))
    rows = [hcat(ts[i:i + cols], 6) for i in range(0, len(ts), cols)]
    sep = np.full((6, rows[0].shape[1], 3), 255, np.uint8)
    return np.vstack([x for r in rows for x in (r, sep)][:-1])


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="ATD-12K root (the folder that contains datasets/test_2k_540p)")
    p.add_argument("--out", default=os.path.join(R, "..", "slide_gallery"))
    p.add_argument("--per_level", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--amt_dir", default=os.path.join(R, "models", "AMT"))
    p.add_argument("--ours", default=None, help="headline AMT-S state dict (default: AMT-S_lpips_m1_lr4e-5_30k)")
    p.add_argument("--sharper", action="store_true", help="also render the adversarial-term model (AMT-S_gan_a003, blend t0 = 4, w = 16)")
    p.add_argument("--sharper_ckpt", default=None)
    p.add_argument("--no_model", action="store_true", help="problem and data images only (no GPU, no checkpoints)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    test = os.path.join(a.data, "datasets", "test_2k_540p")
    annd = os.path.join(a.data, "datasets", "test_2k_annotations")
    if not os.path.isdir(test):
        sys.exit(f"{test} not found: --data must point at the ATD-12K root")
    out = os.path.abspath(a.out)
    if out == R or out.startswith(R + os.sep):
        sys.exit("--out is inside the repository; the frames are copyrighted, write outside it")
    os.makedirs(os.path.join(out, "img"), exist_ok=True)

    # ---- selection
    names = sorted(os.listdir(test))
    ann = {n: json.load(open(os.path.join(annd, n, n + ".json"))) for n in names}
    rng = np.random.RandomState(a.seed)
    sel = []
    for lv in (0, 1, 2):
        pool = [n for n in names if ann[n]["level"] == lv]
        for n in rng.choice(pool, min(a.per_level, len(pool)), replace=False):
            sel.append(dict(name=str(n), src="atd", group="random", note=f"random, {LEVEL_NAME[lv]}"))
    taken = {s["name"] for s in sel}
    sel += [dict(name=n, src="atd", group="picked", note=note) for n, note in PICKED if n in ann and n not in taken]
    for s in sel:
        A = ann[s["name"]]
        r = A["motion_RoI"]  # annotations are at 1080p, frames at 540p
        s.update(dir=os.path.join(test, s["name"]), ext="png", level=A["level"], motion=str(A.get("general_motion_type", "")),
                 roi=[r["x"] / 2, r["y"] / 2, max(r["width"] / 2, 16), max(r["height"] / 2, 16)])
    print(f"{len(sel)} triplets (seed {a.seed}); models: {'none' if a.no_model else a.device}")

    # ---- inputs, truth, average
    for s in sel:
        f1, gt, f3 = (load_rgb(os.path.join(s["dir"], f"frame{k}.{s['ext']}")) for k in (1, 2, 3))
        s["_t"] = {"frame1": f1, "gt": gt, "frame3": f3, "average": 0.5 * (f1 + f3)}
        s["psnr"] = {"average": psnr(s["_t"]["average"], gt)}

    # ---- models
    variants = []
    if not a.no_model:
        from external_baselines import load_amt
        dev = torch.device(a.device)
        model = load_amt(os.path.abspath(a.amt_dir), "S", dev)
        sys.path.insert(0, os.path.abspath(a.amt_dir))
        from utils.utils import InputPadder  # AMT's own package (import after load_amt)
        emb = torch.tensor(0.5).float().view(1, 1, 1, 1).to(dev)

        def find_ckpt(name):
            for base in ("checkpoints", "runs"):
                for f in ("last.pth", "best.pth"):
                    q = os.path.join(R, base, name, f)
                    if os.path.exists(q):
                        return q
            sys.exit(f"checkpoint {name} not found under checkpoints/ or runs/ (pass --ours / --sharper_ckpt, or use --no_model)")

        variants.append(("published", "published AMT-S", {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, None))
        variants.append(("ours", "ours", torch.load(a.ours or find_ckpt("AMT-S_lpips_m1_lr4e-5_30k"), map_location="cpu", weights_only=True), (12.0, 8.0)))
        if a.sharper:
            variants.append(("sharper", "ours, sharper mode", torch.load(a.sharper_ckpt or find_ckpt("AMT-S_gan_a003"), map_location="cpu", weights_only=True), (4.0, 16.0)))

        def predict(i0, i1, blend):
            """AMT forward pass; with blend=(t0, w) also a half-size pass, mixed in where the predicted motion is large (motion-map blend, section 70)."""
            with torch.no_grad():
                p1 = InputPadder(i0.shape, 16)
                a0, a1 = p1.pad(i0, i1)
                o = model(a0, a1, emb, scale_factor=1.0, eval=blend is None)
                pr1 = p1.unpad(o["imgt_pred"]).clamp(0, 1)
                if blend is None:
                    return pr1
                t0, w = blend
                mag = p1.unpad(o["flow0_pred"][0].norm(dim=2).mean(1)[:, None])[0, 0]
                p5 = InputPadder(i0.shape, 32)
                b0, b1 = p5.pad(i0, i1)
                pr5 = p5.unpad(model(b0, b1, emb, scale_factor=0.5, eval=True)["imgt_pred"]).clamp(0, 1)
            mag = torch.from_numpy(cv2.GaussianBlur(mag.cpu().numpy(), (49, 49), 8)).to(dev)
            m = ((mag - t0) / w).clamp(0, 1)[None, None]
            return (1 - m) * pr1 + m * pr5

        for key, _, sd, blend in variants:
            model.load_state_dict(sd)
            model.eval()
            for s in sel:
                t = s["_t"]
                t[key] = predict(t["frame1"][None].to(dev), t["frame3"][None].to(dev), blend)[0].cpu()
                s["psnr"][key] = psnr(t[key], t["gt"])
            print("rendered", key)

    # ---- per-triplet files
    labels = {"frame1": "input: frame 1", "frame3": "input: frame 3", "gt": "real middle frame", "average": "average of inputs"}
    labels.update({k: l for k, l, _, _ in variants})
    mos = {"atd": []}
    for s in sel:
        d = os.path.join(out, "img", s["name"])
        os.makedirs(d, exist_ok=True)
        t = {k: to_u8(v) for k, v in s.pop("_t").items()}
        ps = s["psnr"]
        mos[s["src"]].append(t["gt"])
        files, comps = {}, []
        for k, im in t.items():
            cv2.imwrite(os.path.join(d, f"{k}.png"), im)
            files[k] = f"{k}.png"

        def put(fname, img, title, kind):
            cv2.imwrite(os.path.join(d, fname), img)
            comps.append((fname, title, kind))

        # problem images (no model)
        put("task_question.png", hcat([label(t["frame1"], "input: frame 1"), label(frame_box(question(t["gt"]), AMBER), "predict: frame 2", AMBER),
                                       label(t["frame3"], "input: frame 3")]), "The task: frame 1, ?, frame 3", "problem")
        put("task_answer.png", hcat([label(t["frame1"], "input: frame 1"), label(frame_box(t["gt"], AMBER), "output: real frame 2", AMBER),
                                     label(t["frame3"], "input: frame 3")]), "Input and output (real middle frame)", "problem")
        put("avg_vs_real.png", hcat([label(t["average"], f"average of inputs ({ps['average']:.1f} dB)", RED), label(t["gt"], "real middle frame", GREEN)]),
            "Why averaging fails: ghosts", "problem")
        # model images
        if variants:
            ours_lab = f"ours ({ps['ours']:.1f} dB)"
            put("strip_ours.png", hcat([label(t["frame1"], "input: frame 1"), label(frame_box(t["ours"], BLUE), ours_lab, BLUE), label(t["frame3"], "input: frame 3")]),
                "Inputs and our prediction", "model")
            put("avg_vs_ours.png", hcat([label(t["average"], f"average ({ps['average']:.1f} dB)", RED), label(t["ours"], ours_lab, BLUE),
                                         label(t["gt"], "real frame 2", GREEN)]), "Average vs ours vs real", "model")
            cols = [("gt", "real", GREEN), ("published", f"published ({ps['published']:.1f} dB)", GREY), ("ours", ours_lab, BLUE)]
            if "sharper" in t:
                cols.append(("sharper", f"sharper ({ps['sharper']:.1f} dB)", PURPLE))
            zs = []
            for k, txt, c in cols:
                z = roi_crop(t[k], s["roi"])
                zs.append(label(cv2.resize(z, (480, int(480 * z.shape[0] / z.shape[1])), interpolation=cv2.INTER_CUBIC), txt, c))
            put("zoom_compare.png", hcat(zs), "Zoom on the moving region", "model")
        try:  # looping GIF: frame 1 -> middle -> frame 3 -> middle (Pillow comes with matplotlib / torchvision)
            from PIL import Image
            mid = "ours" if variants else "gt"
            h, w = t["gt"].shape[:2]
            size = (640, int(640 * h / w))
            ims = [Image.fromarray(cv2.cvtColor(cv2.resize(t[k], size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)) for k in ("frame1", mid, "frame3", mid)]
            ims[0].save(os.path.join(d, "loop.gif"), save_all=True, append_images=ims[1:], duration=350, loop=0)
            comps.append(("loop.gif", f"Animated loop (middle = {'ours' if variants else 'real frame'})", "model" if variants else "problem"))
        except ImportError:
            pass
        s["files"], s["comps"] = files, comps
        s["labels"] = {k: labels[k] for k in files}
        del s["dir"]

    # ---- dataset mosaics
    mosaics = []
    for src, title in (("atd", "ATD-12K test frames (Disney and Japanese anime)"),):
        if mos[src]:
            f = f"mosaic_{src}.png"
            cv2.imwrite(os.path.join(out, "img", f), mosaic(mos[src][:24], 6 if len(mos[src]) >= 12 else 4))
            mosaics.append((f, title))
    json.dump(sel, open(os.path.join(out, "gallery.json"), "w"), indent=1)
    write_page(out, sel, mosaics, bool(variants))
    print("wrote", os.path.join(out, "index.html"))


# ---------------------------------------------------------------- page
def write_page(out, sel, mosaics, has_model):
    def fig(src, title, dlname):
        return (f'<figure><a href="{src}" target="_blank"><img loading="lazy" src="{src}" alt="{html.escape(title)}"></a>'
                f'<figcaption>{html.escape(title)} <a class="dl" href="{src}" download="{html.escape(dlname)}">download</a></figcaption></figure>')

    def card(s, kind):
        n, base, ps = s["name"], f"img/{s['name']}/", s["psnr"]
        figs = "".join(fig(base + f, t, f"{n}_{f}") for f, t, k in s["comps"] if k == kind)
        if not figs:
            return ""
        lvl = f"level {s['level']} ({LEVEL_NAME[s['level']]})"
        gain = ps["ours"] - ps["published"] if "ours" in ps else 0.0
        badge = f'<span class="gain {"pos" if gain > 0 else "neg"}">ours vs published {gain:+.1f} dB</span>' if kind == "model" and "ours" in ps else ""
        nums = " &middot; ".join(f"{html.escape(k)} {v:.1f} dB" for k, v in ps.items())
        singles = " ".join(f'<a href="{base}{f}" download="{html.escape(n)}_{f}">{html.escape(s["labels"].get(k, k))}</a>' for k, f in s["files"].items())
        return (f'<section class="card" data-level="{s["level"]}" data-gain="{gain:.2f}"><header><h3>{html.escape(s["note"])}</h3>'
                f'<span class="tag">{lvl}{(" &middot; " + html.escape(s["motion"])) if s["motion"] else ""}</span>{badge}</header>'
                f'<p class="meta"><code>{html.escape(n)}</code> &middot; {nums}</p><div class="figs">{figs}</div>'
                f'<p class="singles">Single frames (PNG, full size): {singles}</p></section>')

    order = [s for g in ("picked", "random") for s in sel if s["group"] == g]
    mos_html = "".join(fig("img/" + f, t, f) for f, t in mosaics)
    problem = "".join(card(s, "problem") for s in order)
    model = "".join(card(s, "model") for s in order) if has_model else '<p class="sub">Not rendered (run without --no_model).</p>'
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Interpolation poster gallery</title><style>
:root{{--bg:#f6f7fb;--card:#fff;--ink:#14171f;--mute:#5b6577;--line:#dde1ea;--acc:#2f6fed;--pos:#1a9a52;--neg:#c23b3b}}
@media (prefers-color-scheme: dark){{:root:not([data-theme="light"]){{--bg:#0f1115;--card:#171a21;--ink:#e8eaf0;--mute:#9aa3b5;--line:#2a2f3a;--acc:#6ea8fe;--pos:#59d98e;--neg:#ff7b7b}}}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}}
main{{max-width:1400px;margin:0 auto;padding:24px 16px 64px}}h1{{margin:0 0 4px;font-size:28px}}h2{{margin:36px 0 6px;font-size:22px}}.sub{{color:var(--mute);margin:0 0 12px}}
nav{{display:flex;gap:8px;flex-wrap:wrap;align-items:center;position:sticky;top:0;background:var(--bg);padding:10px 0;z-index:2;border-bottom:1px solid var(--line)}}
nav a{{text-decoration:none}}nav button{{background:var(--card);color:var(--ink);border:1px solid var(--line);border-radius:8px;padding:5px 11px;cursor:pointer;font:inherit}}nav button.on{{border-color:var(--acc);color:var(--acc)}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px;margin:14px 0}}
.card header{{display:flex;gap:10px;align-items:baseline;flex-wrap:wrap}}.card h3{{margin:0;font-size:17px}}.tag{{color:var(--mute);font-size:13px}}
.gain{{margin-left:auto;font-size:13px;font-weight:600}}.gain.pos{{color:var(--pos)}}.gain.neg{{color:var(--neg)}}
.meta{{color:var(--mute);font-size:12px;margin:2px 0 10px}}.figs{{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:12px}}
figure{{margin:0}}figure img{{width:100%;display:block;border-radius:6px;border:1px solid var(--line);background:#fff}}figcaption{{font-size:13px;color:var(--mute);margin-top:4px}}
a{{color:var(--acc)}}.dl{{margin-left:6px}}.singles{{font-size:12px;color:var(--mute);margin:10px 0 0}}.singles a{{margin-right:8px}}
@media(max-width:520px){{.figs{{grid-template-columns:1fr}}}}
</style></head><body><main>
<h1>Frame interpolation: poster images</h1>
<p class="sub">Given frames 1 and 3 of a hand-drawn animation, predict frame 2. Click any image to open it at full size, or use "download". PSNR is for that single triplet only.
<b>Copyright:</b> these are ATD-12K stills (Disney and Japanese anime), for class use only. Check the terms before using them anywhere public.</p>
<nav><a href="#data">Data</a> &middot; <a href="#problem">Problem</a> &middot; <a href="#model">Model outputs</a> <span style="flex:1"></span>
<button class="on" data-f="all">all</button><button data-f="0">easy</button><button data-f="1">medium</button><button data-f="2">hard</button><button data-f="win">ours +1 dB or more</button></nav>
<h2 id="data">1. The data</h2><p class="sub">Real middle frames of the triplets on this page. The ATD-12K ones are a seeded random sample, not hand-picked.</p><div class="figs">{mos_html}</div>
<h2 id="problem">2. The problem: input, output, and why the naive answer fails</h2>
<p class="sub">These need no model. Picked triplets come first (chosen from the research log), then the random sample.</p>{problem}
<h2 id="model">3. Model outputs</h2><p class="sub">"Ours" is AMT-S fine-tuned on animation with a perceptual loss term, plus a motion-map blend for large motion. "Published" is AMT-S with its released weights.
The detailed comparisons belong to the Evidence poster, so use these only to illustrate the main idea.</p>{model}
</main><script>
document.querySelectorAll('nav button').forEach(b=>b.onclick=()=>{{
  document.querySelectorAll('nav button').forEach(x=>x.classList.toggle('on',x===b));const f=b.dataset.f;
  document.querySelectorAll('.card').forEach(c=>{{c.style.display=(f==='all'||c.dataset.level===f||(f==='win'&&+c.dataset.gain>=1))?'':'none'}});
}});
</script></body></html>"""
    open(os.path.join(out, "index.html"), "w", encoding="utf-8").write(page)


if __name__ == "__main__":
    main()
