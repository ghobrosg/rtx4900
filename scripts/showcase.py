"""Local comparison page for presentations, in the style of research project pages (RESEARCH_LOG.md section 48). Outputs go OUTSIDE the repository (frames are copyrighted).

Stages (run as separate processes: AMT and SEA-RAFT both define a top-level package named utils):
  select  OUT ATD12K_DATA [--per_level 4] [--seed 0]   stratified random choice of ATD-12K test triplets (recorded in OUT/selection.json)
  unet    OUT ATD12K_DATA --runs runs                  our U-Nets: A (image-only) and B (flow-guided), animation-trained
  amt     OUT ATD12K_DATA --amt_dir ../external/AMT --ft runs/AMT-S_atd/best.pth   AMT-S zero-shot, fine-tuned, and weight blends 0.25 / 0.5 / 0.75
  page    OUT                                          writes OUT/index.html (open it in a browser)
Every method image is stored with its per-triplet PSNR. Triplets are random (seeded), not cherry-picked; the page says so.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "inference"))
sys.path.insert(0, os.path.join(HERE, "diagnostics"))


def jload(path, default):
    return json.load(open(path)) if os.path.exists(path) else default


def jsave(path, obj):
    json.dump(obj, open(path, "w"), indent=1)


def load_rgb(path):
    a = cv2.imread(path, cv2.IMREAD_UNCHANGED)[..., :3].astype(np.float32) / 255.0
    return torch.from_numpy(cv2.cvtColor(a, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)


def save_jpg(t, path):
    a = (t.clamp(0, 1) * 255 + 0.5).byte().permute(1, 2, 0).cpu().numpy()
    cv2.imwrite(path, cv2.cvtColor(a, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])


def register(out, key, label, group):
    ms = jload(os.path.join(out, "methods.json"), [])
    ms = [m for m in ms if m["key"] != key] + [dict(key=key, label=label, group=group)]
    jsave(os.path.join(out, "methods.json"), ms)


def record(out, name, key, pred, gt):
    from models.frame_interp.metrics import psnr
    d = jload(os.path.join(out, "metrics.json"), {})
    d.setdefault(name, {})[key] = round(psnr(pred[None], gt[None], reduce=False).item(), 2)
    jsave(os.path.join(out, "metrics.json"), d)
    save_jpg(pred, os.path.join(out, "img", name, f"{key}.jpg"))


def select(a):
    base = os.path.join(a.data, "datasets")
    names = sorted(os.listdir(os.path.join(base, "test_2k_540p")))
    ann = {n: json.load(open(os.path.join(base, "test_2k_annotations", n, n + ".json"))) for n in names}
    rng = np.random.RandomState(a.seed)
    sel = []
    for lv in (0, 1, 2):
        pool = [n for n in names if ann[n]["level"] == lv]
        for n in rng.choice(pool, a.per_level, replace=False):
            r = ann[n]["motion_RoI"]
            sel.append(dict(name=n, level=lv, motion=str(ann[n].get("general_motion_type", "")), roi=[r["x"] / 2, r["y"] / 2, max(r["width"] / 2, 16), max(r["height"] / 2, 16)]))
    os.makedirs(a.out, exist_ok=True)
    jsave(os.path.join(a.out, "selection.json"), sel)
    for s in sel:
        os.makedirs(os.path.join(a.out, "img", s["name"]), exist_ok=True)
        for k, tag in ((1, "frame1"), (2, "gt"), (3, "frame3")):
            save_jpg(load_rgb(os.path.join(base, "test_2k_540p", s["name"], f"frame{k}.png")), os.path.join(a.out, "img", s["name"], f"{tag}.jpg"))
    print(f"selected {len(sel)} triplets (seed {a.seed}, {a.per_level} per difficulty level)")


def frames(a, name):
    base = os.path.join(a.data, "datasets", "test_2k_540p", name)
    return [load_rgb(os.path.join(base, f"frame{k}.png")) for k in (1, 2, 3)]


def unet(a):
    from common import Interpolator
    dev = torch.device("cuda")
    sel = jload(os.path.join(a.out, "selection.json"), [])
    for key, label, ck in (("a_unet", "A: image-only U-Net", "A_atd/best.pth"), ("b_unet", "B: flow-guided U-Net", "B_atd_frozen/best.pth")):
        it = Interpolator(os.path.join(a.runs, ck), dev)
        register(a.out, key, label, "ours")
        for s in sel:
            i0, gt, i1 = frames(a, s["name"])
            record(a.out, s["name"], key, it(i0[None].to(dev), i1[None].to(dev))[0].cpu(), gt)
        del it
        torch.cuda.empty_cache()
    print("U-Net outputs done")


def amt(a):
    from external_baselines import load_amt
    dev = torch.device("cuda")
    amt_dir = os.path.abspath(a.amt_dir)
    model = load_amt(amt_dir, a.size, dev)
    zs = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    ft = torch.load(a.ft, map_location="cpu", weights_only=True)
    sys.path.insert(0, amt_dir)
    from utils.utils import InputPadder
    emb = torch.tensor(0.5).float().view(1, 1, 1, 1).to(dev)
    sel = jload(os.path.join(a.out, "selection.json"), [])
    pre = f"AMT-{a.size}"
    for al, key, label in ((0.0, "amt_a0", f"{pre} zero-shot (published weights)"), (0.25, "amt_a25", f"{pre} blend 0.25"), (0.5, "amt_a50", f"{pre} blend 0.5"),
                           (0.75, "amt_a75", f"{pre} blend 0.75"), (1.0, "amt_a100", f"{pre} fine-tuned on ATD-12K")):
        model.load_state_dict({k: ((1 - al) * zs[k].float() + al * ft[k].float()).to(zs[k].dtype) if zs[k].is_floating_point() else zs[k] for k in zs})
        model.eval()
        register(a.out, key, label, "amt")
        for s in sel:
            i0, gt, i1 = (t[None].to(dev) for t in frames(a, s["name"]))
            padder = InputPadder(i0.shape, 16)
            a0, a1 = padder.pad(i0, i1)
            with torch.no_grad():
                pr = padder.unpad(model(a0, a1, emb, scale_factor=1.0, eval=True)["imgt_pred"]).clamp(0, 1)
            record(a.out, s["name"], key, pr[0].cpu(), gt[0].cpu())
    print("AMT outputs done")


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Motion-guided animation interpolation</title>
<style>
:root{--bg:#0f1115;--card:#171a21;--ink:#e8eaf0;--mute:#9aa3b5;--acc:#6ea8fe;--line:#2a2f3a}
@media (prefers-color-scheme: light){:root{--bg:#f6f7fb;--card:#fff;--ink:#14171f;--mute:#5b6577;--acc:#2f6fed;--line:#dde1ea}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,Segoe UI,Roboto,sans-serif}
main{max-width:1280px;margin:0 auto;padding:24px 16px 64px}h1{font-size:30px;margin:8px 0 4px}h2{margin:36px 0 8px;font-size:22px}
p.sub{color:var(--mute);margin:0 0 16px}.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px}
table{border-collapse:collapse;width:100%}th,td{padding:6px 10px;border-bottom:1px solid var(--line);text-align:right}th:first-child,td:first-child{text-align:left}
.thumbs{display:flex;gap:8px;flex-wrap:wrap;margin:8px 0 12px}.thumbs button{border:2px solid var(--line);padding:0;border-radius:8px;overflow:hidden;background:none;cursor:pointer;width:112px}
.thumbs button.on{border-color:var(--acc)}.thumbs img{display:block;width:100%}.thumbs span{display:block;font-size:11px;color:var(--mute);padding:2px 4px}
.ctrl{display:flex;gap:18px;align-items:center;flex-wrap:wrap;margin:8px 0}.ctrl label{color:var(--mute);font-size:14px}
button.btn{background:var(--card);color:var(--ink);border:1px solid var(--line);border-radius:8px;padding:6px 12px;cursor:pointer}button.btn.on{border-color:var(--acc);color:var(--acc)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:12px}.tile{background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden}
.tile .lab{padding:6px 10px;font-size:14px;display:flex;justify-content:space-between;gap:8px}.tile .lab b{font-weight:600}.tile .lab i{color:var(--mute);font-style:normal}
.fr{width:100%;background-repeat:no-repeat;background-color:#000}.hl{outline:2px solid var(--acc);outline-offset:-2px}
.note{color:var(--mute);font-size:13px;margin-top:10px}input[type=range]{width:min(420px,90%)}
.big{display:grid;grid-template-columns:1fr 1fr;gap:12px}@media(max-width:800px){.big{grid-template-columns:1fr}}
</style></head><body><main>
<h1>Motion-guided frame interpolation for animation</h1>
<p class="sub">CSC490 capstone. We interpolate the middle frame between two animation frames. Everything on this page is computed from our own models and the published AMT weights; images are ATD-12K test frames (for class use only).</p>

<h2>Results on the ATD-12K test set (2,000 triplets)</h2>
<div class="card"><table>
<tr><th>Model</th><th>PSNR (dB)</th><th>What it is</th></tr>
<tr><td>A: image-only U-Net (animation-trained)</td><td>28.03</td><td>sees only the two frames</td></tr>
<tr><td>B: flow-guided U-Net (animation-trained)</td><td>29.15</td><td>same network plus SEA-RAFT optical flow (+1.1 dB over A, 3 seeds)</td></tr>
<tr><td>AMT-S, published weights</td><td>28.88</td><td>no animation training</td></tr>
<tr><td>AMT-S, fine-tuned on ATD-12K</td><td>29.33</td><td>+0.45 dB, but lines get softer (LPIPS and edge scores worsen)</td></tr>
</table><p class="note">Single-seed numbers except the A versus B comparison. PSNR rewards pixel accuracy and can prefer blur, so look at the lines in the crops below.</p></div>

<h2>Side-by-side comparison</h2>
<p class="sub">Each tile loops frame 1, the prediction, frame 3, the prediction. The first tile shows the real middle frame. These triplets are a seeded random sample (4 per difficulty level), not hand-picked.</p>
<div class="thumbs" id="thumbs"></div>
<div class="ctrl"><label>Speed <input type="range" id="fps" min="1" max="8" value="3"> <span id="fpsv">3</span> fps</label>
<button class="btn" id="reg">Zoom on the moving region</button><span id="info" class="sub" style="margin:0"></span></div>
<div class="grid" id="grid"></div>

<h2>Fidelity slider: blend the published and the fine-tuned AMT weights</h2>
<p class="sub">Weight 0 is the published model, 1 is the fine-tuned one. Intermediate settings keep most of the PSNR gain while giving up less line sharpness. No retraining is needed.</p>
<div class="card"><div class="ctrl"><label>Blend <input type="range" id="al" min="0" max="4" value="0" step="1"> <span id="alv"></span></label></div>
<div class="big"><div class="tile"><div class="lab"><b>Ground truth</b></div><div class="fr" id="slgt"></div></div><div class="tile"><div class="lab"><b id="slab"></b><i id="spsnr"></i></div><div class="fr" id="slpred"></div></div></div>
<table style="margin-top:12px"><tr><th>Blend</th><th>PSNR</th><th>LPIPS (lower better)</th><th>Chamfer (lower better)</th></tr>
<tr><td>0 (published)</td><td>28.880</td><td>0.0725</td><td>10.17</td></tr><tr><td>0.25</td><td>29.064</td><td>0.0727</td><td>11.35</td></tr><tr><td>0.5</td><td>29.204</td><td>0.0747</td><td>12.49</td></tr>
<tr><td>0.75</td><td>29.300</td><td>0.0784</td><td>13.75</td></tr><tr><td>1 (fine-tuned)</td><td>29.330</td><td>0.0838</td><td>15.91</td></tr></table>
<p class="note">Full ATD-12K test set, 2,000 triplets. The slider image is the triplet selected above.</p></div>
<p class="note">Notes: PSNR values under each tile are for that single triplet. Fine-tuned AMT is trained on ATD-12K only. Published AMT: Li et al., CVPR 2023 (licence CC BY-NC 4.0). Dataset: Siyao et al., CVPR 2021.</p>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent);
let cur=0,fps=3,tick=0,zoom=false;const W=960,H=540;
const $=id=>document.getElementById(id);
const methods=[{key:'gt',label:'Ground truth'}].concat(D.methods);
function src(n,k){return 'img/'+n+'/'+k+'.jpg'}
function style(el,roi){
  if(!zoom){el.style.aspectRatio='16/9';el.style.backgroundSize='100% 100%';el.style.backgroundPosition='0 0';return}
  const [x,y,w,h]=roi;const rw=Math.min(w,W),rh=Math.min(h,H);
  el.style.aspectRatio=(rw/rh).toFixed(3);el.style.backgroundSize=(100*W/rw)+'% '+(100*H/rh)+'%';
  el.style.backgroundPosition=(W>rw?100*Math.min(x,W-rw)/(W-rw):0)+'% '+(H>rh?100*Math.min(y,H-rh)/(H-rh):0)+'%';
}
function build(){
  const s=D.sel[cur];$('info').textContent='level '+s.level+(s.motion?' | '+s.motion:'');
  const g=$('grid');g.innerHTML='';
  methods.forEach(m=>{const t=document.createElement('div');t.className='tile';
    const p=m.key==='gt'?'':(D.metrics[s.name]||{})[m.key];
    t.innerHTML='<div class="lab"><b>'+m.label+'</b><i>'+(p!==undefined&&p!==''?p+' dB':'')+'</i></div><div class="fr" data-k="'+m.key+'"></div>';g.appendChild(t)});
  document.querySelectorAll('.fr[data-k]').forEach(el=>style(el,s.roi));frame();slider();
}
function frame(){
  const s=D.sel[cur],seq=['frame1','X','frame3','X'][tick%4];
  document.querySelectorAll('.fr[data-k]').forEach(el=>{const k=el.dataset.k;const f=seq==='X'?(k==='gt'?'gt':k):seq;el.style.backgroundImage='url('+src(s.name,f)+')';
    el.parentElement.classList.toggle('hl',seq==='X'&&k!=='gt')});
}
function slider(){
  const s=D.sel[cur],keys=['amt_a0','amt_a25','amt_a50','amt_a75','amt_a100'],vals=['0 (published)','0.25','0.5','0.75','1 (fine-tuned)'];
  const i=+$('al').value,k=keys[i];$('alv').textContent=vals[i];
  [$('slgt'),$('slpred')].forEach(e=>style(e,s.roi));
  $('slgt').style.backgroundImage='url('+src(s.name,'gt')+')';
  const ok=(D.metrics[s.name]||{})[k]!==undefined;
  $('slpred').style.backgroundImage=ok?'url('+src(s.name,k)+')':'none';
  $('slab').textContent='AMT-S, blend '+vals[i];$('spsnr').textContent=ok?D.metrics[s.name][k]+' dB':'(not rendered)';
}
D.sel.forEach((s,i)=>{const b=document.createElement('button');b.innerHTML='<img src="'+src(s.name,'gt')+'"><span>level '+s.level+'</span>';
  b.onclick=()=>{cur=i;document.querySelectorAll('.thumbs button').forEach((x,j)=>x.classList.toggle('on',j===i));build()};
  if(i===0)b.classList.add('on');$('thumbs').appendChild(b)});
$('fps').oninput=e=>{fps=+e.target.value;$('fpsv').textContent=fps;clearInterval(T);T=setInterval(()=>{tick++;frame()},1000/fps)};
$('reg').onclick=e=>{zoom=!zoom;e.target.classList.toggle('on',zoom);build()};
$('al').oninput=slider;
let T=setInterval(()=>{tick++;frame()},1000/fps);build();
</script></body></html>
"""


def page(a):
    data = dict(sel=jload(os.path.join(a.out, "selection.json"), []), methods=jload(os.path.join(a.out, "methods.json"), []), metrics=jload(os.path.join(a.out, "metrics.json"), {}))
    order = {"ours": 0, "amt": 1}
    data["methods"].sort(key=lambda m: (order.get(m["group"], 9), m["key"]))
    open(os.path.join(a.out, "index.html"), "w", encoding="utf-8").write(PAGE.replace("__DATA__", json.dumps(data)))
    print("wrote", os.path.join(a.out, "index.html"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for nm in ("select", "unet", "amt"):
        q = sub.add_parser(nm)
        q.add_argument("out")
        q.add_argument("data")
        if nm == "select":
            q.add_argument("--per_level", type=int, default=4)
            q.add_argument("--seed", type=int, default=0)
        if nm == "unet":
            q.add_argument("--runs", default="runs")
        if nm == "amt":
            q.add_argument("--amt_dir", required=True)
            q.add_argument("--ft", required=True)
            q.add_argument("--size", default="S")
    q = sub.add_parser("page")
    q.add_argument("out")
    a = p.parse_args()
    {"select": select, "unet": unet, "amt": amt, "page": page}[a.cmd](a)


if __name__ == "__main__":
    main()
