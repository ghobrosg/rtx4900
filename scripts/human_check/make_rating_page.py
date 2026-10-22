"""Builds a small blind pairwise rating page (local HTML, no server) for a human check of line quality (RESEARCH_LOG.md section 61). Outputs go OUTSIDE the repository (the frames are copyrighted).

Stimuli: seeded-random ATD-12K test triplets; AMT-S predictions of the published model, the plain fine-tune and the headline LPIPS-term fine-tune are cropped around the annotated motion region
(192x108 px, shown 3x enlarged) next to the real middle frame. Pairs: 'ours vs published' and 'ours vs plain fine-tune' (model identities hidden, left/right randomised per rater), plus catch trials
(real frame vs a blurred copy of it). The rater page stores answers in the browser and offers a JSON download; it asks only for a self-chosen alias (no personal data).

usage: python -I scripts/human_check/make_rating_page.py ATD12K_DATA OUT_DIR --amt_dir models/AMT --ours runs/AMT-S_lpips_m1_lr4e-5_30k/last.pth --plain runs/AMT-S_atd/last.pth [--n 60] [--seed 1]
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, "..", "diagnostics"))
from atd12k_check import load_rgb  # noqa: E402
from external_baselines import load_amt  # noqa: E402

CW, CH, ZOOM = 192, 108, 3

PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Which lines look better?</title>
<style>
:root{--bg:#0f1115;--card:#171a21;--ink:#e8eaf0;--mute:#9aa3b5;--acc:#6ea8fe;--line:#2a2f3a}
@media (prefers-color-scheme: light){:root{--bg:#f6f7fb;--card:#fff;--ink:#14171f;--mute:#5b6577;--acc:#2f6fed;--line:#dde1ea}}
body{margin:0;background:var(--bg);color:var(--ink);font:17px/1.5 system-ui,Segoe UI,Roboto,sans-serif}main{max-width:1280px;margin:0 auto;padding:20px 16px 60px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px;margin:12px 0}h1{font-size:26px;margin:6px 0}.mute{color:var(--mute)}
.row{display:flex;gap:16px;flex-wrap:wrap;justify-content:center}.im{text-align:center}.im img{display:block;max-width:100%;border:2px solid var(--line);border-radius:8px}
button{background:var(--card);color:var(--ink);border:2px solid var(--line);border-radius:10px;padding:12px 22px;font-size:18px;cursor:pointer}button:hover{border-color:var(--acc)}
.choices{display:flex;gap:14px;justify-content:center;margin-top:14px;flex-wrap:wrap}input[type=text]{background:var(--card);color:var(--ink);border:2px solid var(--line);border-radius:8px;padding:8px 12px;font-size:17px}
.bar{height:8px;background:var(--line);border-radius:4px;overflow:hidden}.bar div{height:100%;background:var(--acc)}
</style></head><body><main>
<h1>Which image has the cleaner lines?</h1>
<div id="intro" class="card">
<p>You will see a <b>reference</b> (the real frame) and two computer-made versions, <b>A</b> and <b>B</b>, of the same small region, enlarged. Choose the one whose <b>lines and edges look cleaner, sharper and closer to the reference</b>.
Ignore small differences in brightness. If you really cannot tell, choose <i>no difference</i>. There are no right answers; it takes about five minutes.</p>
<p class="mute">Your answers are stored only in this browser until you press download at the end. Please enter any alias (no real name needed).</p>
<p><input type="text" id="alias" placeholder="alias, e.g. R7"> <button id="go">Start</button></p></div>
<div id="trial" class="card" style="display:none">
<div class="bar"><div id="prog" style="width:0%"></div></div><p class="mute" id="count"></p>
<div class="row"><div class="im"><div class="mute">reference (real frame)</div><img id="ref"></div></div>
<div class="row"><div class="im"><div>A</div><img id="ia"></div><div class="im"><div>B</div><img id="ib"></div></div>
<div class="choices"><button data-c="A">A is cleaner</button><button data-c="none">no difference</button><button data-c="B">B is cleaner</button></div></div>
<div id="done" class="card" style="display:none"><h1>Thank you!</h1><p>Please press the button and send the downloaded file to the project team.</p><p><button id="dl">Download my answers</button></p></div>
<script id="pairs" type="application/json">__PAIRS__</script>
<script>
const P=JSON.parse(document.getElementById('pairs').textContent);const $=id=>document.getElementById(id);
let order=[],i=0,alias='',res=[],t0=0;
function hash(s){let h=2166136261;for(const c of s){h^=c.charCodeAt(0);h=Math.imul(h,16777619)}return h>>>0}
function rng(seed){let a=seed;return()=>{a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296}}
function show(){if(i>=order.length){$('trial').style.display='none';$('done').style.display='block';return}
  const p=order[i];$('ref').src=p.ref;$('ia').src=p.a;$('ib').src=p.b;$('count').textContent='pair '+(i+1)+' of '+order.length;$('prog').style.width=(100*i/order.length)+'%';t0=Date.now()}
$('go').onclick=()=>{alias=$('alias').value.trim()||'anon';const r=rng(hash(alias));
  let pool=P.pairs.slice();for(let k=pool.length-1;k>0;k--){const j=Math.floor(r()*(k+1));[pool[k],pool[j]]=[pool[j],pool[k]]}
  const catches=pool.filter(p=>p.type==='catch'),normal=pool.filter(p=>p.type!=='catch').slice(0,P.per_rater-catches.length);
  order=normal.concat(catches);for(let k=order.length-1;k>0;k--){const j=Math.floor(r()*(k+1));[order[k],order[j]]=[order[j],order[k]]}
  order=order.map(p=>{const flip=r()<0.5;return Object.assign({},p,{flip:flip,a:flip?p.y:p.x,b:flip?p.x:p.y})});
  $('intro').style.display='none';$('trial').style.display='block';show()};
document.querySelectorAll('.choices button').forEach(b=>b.onclick=()=>{const p=order[i],c=b.dataset.c;
  let pick='none';if(c==='A')pick=p.flip?'y':'x';if(c==='B')pick=p.flip?'x':'y';
  res.push({alias:alias,pair:p.id,type:p.type,triplet:p.triplet,x:p.x_model,y:p.y_model,flip:p.flip,choice:c,pick:pick,seconds:(Date.now()-t0)/1000});
  try{localStorage.setItem('ratings_'+alias,JSON.stringify(res))}catch(e){}i++;show()});
$('dl').onclick=()=>{const blob=new Blob([JSON.stringify({alias:alias,results:res},null,1)],{type:'application/json'});const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='ratings_'+alias+'.json';a.click()};
</script></main></body></html>
"""


def crop(img, cx, cy):
    x0 = int(min(max(cx - CW // 2, 0), img.shape[1] - CW))
    y0 = int(min(max(cy - CH // 2, 0), img.shape[0] - CH))
    return img[y0:y0 + CH, x0:x0 + CW]


def save(path, rgb):
    big = np.clip(cv2.resize(rgb, (CW * ZOOM, CH * ZOOM), interpolation=cv2.INTER_CUBIC), 0.0, 1.0)  # float [0, 1] -> 8-bit (writing floats directly gives black images)
    cv2.imwrite(path, cv2.cvtColor((big * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("out")
    p.add_argument("--amt_dir", required=True)
    p.add_argument("--ours", required=True)
    p.add_argument("--plain", required=True)
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--per_rater", type=int, default=30)
    a = p.parse_args()
    dev = torch.device("cuda")
    amt_dir = os.path.abspath(a.amt_dir)
    model = load_amt(amt_dir, "S", dev)
    zs = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    sys.path.insert(0, amt_dir)
    from utils.utils import InputPadder
    base = os.path.join(a.data, "datasets")
    names = sorted(os.listdir(os.path.join(base, "test_2k_540p")))
    rng = np.random.RandomState(a.seed)
    sel = [str(x) for x in rng.choice(names, a.n, replace=False)]
    os.makedirs(os.path.join(a.out, "img"), exist_ok=True)
    emb = torch.tensor(0.5).float().view(1, 1, 1, 1).to(dev)
    weights = {"published": zs, "plain": torch.load(a.plain, map_location="cpu", weights_only=True), "ours": torch.load(a.ours, map_location="cpu", weights_only=True)}
    preds = {k: {} for k in weights}
    gts, rois = {}, {}
    for n in sel:
        ann = json.load(open(os.path.join(base, "test_2k_annotations", n, n + ".json")))
        r = ann["motion_RoI"]
        rois[n] = (r["x"] / 2 + r["width"] / 4, r["y"] / 2 + r["height"] / 4)
        gts[n] = load_rgb(os.path.join(base, "test_2k_540p", n, "frame2.png")).permute(1, 2, 0).numpy()
    for mname, sd in weights.items():
        model.load_state_dict(sd)
        model.eval()
        for n in sel:
            i0, i1 = (load_rgb(os.path.join(base, "test_2k_540p", n, f"frame{k}.png"))[None].to(dev) for k in (1, 3))
            padder = InputPadder(i0.shape, 16)
            a0, a1 = padder.pad(i0, i1)
            with torch.no_grad():
                preds[mname][n] = padder.unpad(model(a0, a1, emb, scale_factor=1.0, eval=True)["imgt_pred"]).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
    pairs = []

    def add(pid, ptype, n, xm, ym, xf, yf, reff):
        pairs.append(dict(id=pid, type=ptype, triplet=n, x_model=xm, y_model=ym, x=xf, y=yf, ref=reff))

    for n in sel:
        cx, cy = rois[n]
        tag = n.replace("/", "_")
        for k, arr in (("ref", gts[n]), ("pub", preds["published"][n]), ("plain", preds["plain"][n]), ("ours", preds["ours"][n])):
            save(os.path.join(a.out, "img", f"{tag}_{k}.png"), crop(arr, cx, cy))
        save(os.path.join(a.out, "img", f"{tag}_blur.png"), cv2.GaussianBlur(crop(gts[n], cx, cy), (0, 0), 2.5))
    k_pub, k_plain, k_catch = a.n * 2 // 3, a.n // 3, 4
    for n in sel[:k_pub]:
        t = n.replace("/", "_")
        add(f"pub_{t}", "ours_vs_published", n, "ours", "published", f"img/{t}_ours.png", f"img/{t}_pub.png", f"img/{t}_ref.png")
    for n in sel[k_pub:k_pub + k_plain]:
        t = n.replace("/", "_")
        add(f"plain_{t}", "ours_vs_plain", n, "ours", "plain", f"img/{t}_ours.png", f"img/{t}_plain.png", f"img/{t}_ref.png")
    for n in sel[-k_catch:]:
        t = n.replace("/", "_")
        add(f"catch_{t}", "catch", n, "real", "blurred", f"img/{t}_ref.png", f"img/{t}_blur.png", f"img/{t}_ref.png")
    meta = dict(pairs=pairs, per_rater=a.per_rater, seed=a.seed, models=dict(ours=a.ours, plain=a.plain))
    open(os.path.join(a.out, "index.html"), "w", encoding="utf-8").write(PAGE.replace("__PAIRS__", json.dumps(meta)))
    json.dump(meta, open(os.path.join(a.out, "pairs.json"), "w"), indent=1)
    print(f"wrote {len(pairs)} pairs ({k_pub} ours-vs-published, {k_plain} ours-vs-plain, {k_catch} catch) to {a.out}/index.html; each rater sees {a.per_rater}")


if __name__ == "__main__":
    main()
