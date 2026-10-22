"""Local comparison page for presentations (RESEARCH_LOG.md section 48). Outputs go OUTSIDE the repository (frames are copyrighted).

Stages (run as separate processes: AMT and SEA-RAFT both define a top-level package named utils):
  select    OUT ATD12K_DATA [--per_level 4] [--seed 0] [--hard 4 --csv PER_TRIPLET.csv]   seeded random triplets (4 per level) plus the hardest cases for our best model B
  unet      OUT ATD12K_DATA --runs runs      frame average, SEA-RAFT warp (no training), and our U-Nets A / B / C variants
  amt       OUT ATD12K_DATA --amt_dir models/AMT --ft runs/AMT-S_atd/best.pth     AMT-S zero-shot, fine-tuned, and weight blends 0.25 / 0.5 / 0.75
  amtmodel  OUT ATD12K_DATA --amt_dir models/AMT --ft CKPT --size S --key KEY --label LABEL [--stage_psnr 29.4]   one more fine-tuned AMT (becomes a stage of the progression)
  page      OUT                               writes OUT/index.html (open it in a browser)
Every method image is stored with its per-triplet PSNR and an error map (|prediction - truth| x4, inferno colours). Random triplets are seeded, not cherry-picked;
the hard cases are chosen by the lowest PSNR of model B on the test set, and the page labels them as such.
"""
import argparse
import csv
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

# Test-set PSNR (ATD-12K, 2,000 triplets) of each stage of the progression; sources: RESEARCH_LOG.md sections 24-30. Stages are shown in this order.
STAGES = [
    ("avg", "Frame average (no learning)", 24.82),
    ("warp", "Warp with SEA-RAFT flow (no training)", 28.37),
    ("a_vimeo", "A: image-only U-Net, trained on Vimeo", 27.57),
    ("a_unet", "A: image-only U-Net, trained on animation", 28.03),
    ("ctrl", "B: flow-guided U-Net (Vimeo, SEA-RAFT frozen)", 28.68),
    ("c_tuned", "C: SEA-RAFT fine-tuned jointly (Vimeo)", 28.87),
    ("b_unet", "B: flow-guided U-Net, trained on animation", 29.15),
    ("amt_a0", "AMT-S, published weights", 28.88),
    ("amt_a100", "AMT-S, fine-tuned on ATD-12K", 29.33),
]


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
    folder = os.path.join(out, "img", name)
    save_jpg(pred, os.path.join(folder, f"{key}.jpg"))
    err = ((pred - gt).abs().mean(0).clamp(0, 0.25) / 0.25).numpy()
    cv2.imwrite(os.path.join(folder, f"err_{key}.jpg"), cv2.applyColorMap((err * 255).astype(np.uint8), cv2.COLORMAP_INFERNO), [cv2.IMWRITE_JPEG_QUALITY, 90])


def frames(a, name):
    base = os.path.join(a.data, "datasets", "test_2k_540p", name)
    return [load_rgb(os.path.join(base, f"frame{k}.png")) for k in (1, 2, 3)]


def select(a):
    base = os.path.join(a.data, "datasets")
    names = sorted(os.listdir(os.path.join(base, "test_2k_540p")))
    ann = {n: json.load(open(os.path.join(base, "test_2k_annotations", n, n + ".json"))) for n in names}
    rng = np.random.RandomState(a.seed)
    sel = []

    def add(n, tag):
        r = ann[n]["motion_RoI"]
        sel.append(dict(name=n, level=ann[n]["level"], tag=tag, motion=str(ann[n].get("general_motion_type", "")),
                        roi=[r["x"] / 2, r["y"] / 2, max(r["width"] / 2, 16), max(r["height"] / 2, 16)]))

    for lv in (0, 1, 2):
        for n in rng.choice([n for n in names if ann[n]["level"] == lv], a.per_level, replace=False):
            add(n, "random")
    if a.hard:
        rows = list(csv.DictReader(open(a.csv)))
        chosen = {s["name"] for s in sel}
        rows = sorted((r for r in rows if r["triplet"] not in chosen), key=lambda r: float(r["B_atd_frozen|psnr"]))
        for r in rows[:a.hard]:
            add(r["triplet"], "hard")
    os.makedirs(a.out, exist_ok=True)
    jsave(os.path.join(a.out, "selection.json"), sel)
    base_t = os.path.join(base, "test_2k_540p")
    for s in sel:
        os.makedirs(os.path.join(a.out, "img", s["name"]), exist_ok=True)
        for k, tag in ((1, "frame1"), (2, "gt"), (3, "frame3")):
            save_jpg(load_rgb(os.path.join(base_t, s["name"], f"frame{k}.png")), os.path.join(a.out, "img", s["name"], f"{tag}.jpg"))
    print(f"selected {len(sel)} triplets: {sum(s['tag'] == 'random' for s in sel)} random (seed {a.seed}), {sum(s['tag'] == 'hard' for s in sel)} hard")


def unet(a):
    from common import Interpolator
    from models.frame_interp.searaft import estimate_flow, load_searaft
    from models.frame_interp.splatting import midpoint_images
    dev = torch.device("cuda")
    sel = jload(os.path.join(a.out, "selection.json"), [])
    register(a.out, "avg", "Frame average (no learning)", "baseline")
    register(a.out, "warp", "Warp with SEA-RAFT flow (no training)", "baseline")
    raft = load_searaft(dev, cfg="config/eval/sintel-M.json", hf_id="MemorySlices/Tartan-C-T-TSKH432x960-M", scale=0)
    for s in sel:
        i0, gt, i1 = frames(a, s["name"])
        record(a.out, s["name"], "avg", 0.5 * (i0 + i1), gt)
        d0, d1 = i0[None].to(dev), i1[None].to(dev)
        with torch.no_grad():
            w0, w1 = midpoint_images(d0, d1, estimate_flow(raft, d0, d1), estimate_flow(raft, d1, d0))
        record(a.out, s["name"], "warp", (0.5 * (w0 + w1)).clamp(0, 1)[0].cpu(), gt)
    del raft
    torch.cuda.empty_cache()
    for key, label, ck in (("a_vimeo", "A: image-only U-Net, trained on Vimeo", "A/best.pth"),
                           ("a_unet", "A: image-only U-Net, trained on animation", "A_atd/best.pth"),
                           ("ctrl", "B: flow-guided U-Net (Vimeo, SEA-RAFT frozen)", "C_control_tskh432/best.pth"),
                           ("c_tuned", "C: SEA-RAFT fine-tuned jointly (Vimeo)", "C_tskh432/best.pth"),
                           ("b_unet", "B: flow-guided U-Net, trained on animation", "B_atd_frozen/best.pth")):
        it = Interpolator(os.path.join(a.runs, ck), dev)
        register(a.out, key, label, "ours")
        for s in sel:
            i0, gt, i1 = frames(a, s["name"])
            record(a.out, s["name"], key, it(i0[None].to(dev), i1[None].to(dev))[0].cpu(), gt)
        del it
        torch.cuda.empty_cache()
    print("baseline and U-Net outputs done")


def amt_run(a, variants):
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
    scale = float(getattr(a, "scale", 1.0))
    tau = getattr(a, "tau", None)
    prox = {}
    if tau is not None:  # per-triplet input-scale policy (RESEARCH_LOG.md section 59): scale only when the motion proxy is at least tau
        import csv as _csv
        prox = {r[1]: float(r[2]) for r in _csv.reader(open(a.proxy)) if r[0] == "test"}
    for al, key, label in variants:
        model.load_state_dict({k: ((1 - al) * zs[k].float() + al * ft[k].float()).to(zs[k].dtype) if zs[k].is_floating_point() else zs[k] for k in zs})
        model.eval()
        register(a.out, key, label, "amt")
        for s in sel:
            i0, gt, i1 = (t[None].to(dev) for t in frames(a, s["name"]))
            sc = scale if (tau is None or prox.get(s["name"], 0.0) >= tau) else 1.0
            padder = InputPadder(i0.shape, int(round(16 / sc)))
            a0, a1 = padder.pad(i0, i1)
            with torch.no_grad():
                pr = padder.unpad(model(a0, a1, emb, scale_factor=sc, eval=True)["imgt_pred"]).clamp(0, 1)
            record(a.out, s["name"], key, pr[0].cpu(), gt[0].cpu())


def amt(a):
    pre = f"AMT-{a.size}"
    amt_run(a, [(0.0, "amt_a0", f"{pre} zero-shot (published weights)"), (0.25, "amt_a25", f"{pre} blend 0.25"), (0.5, "amt_a50", f"{pre} blend 0.5"),
                (0.75, "amt_a75", f"{pre} blend 0.75"), (1.0, "amt_a100", f"{pre} fine-tuned on ATD-12K")])
    print("AMT outputs done")


def amtmodel(a):
    amt_run(a, [(1.0, a.key, a.label)])
    extra = jload(os.path.join(a.out, "extra_stages.json"), [])
    extra = [e for e in extra if e["key"] != a.key] + [dict(key=a.key, label=a.label, psnr=a.stage_psnr)]
    jsave(os.path.join(a.out, "extra_stages.json"), extra)
    print("added", a.key)


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Motion-guided animation interpolation</title>
<style>
:root{--bg:#0f1115;--card:#171a21;--ink:#e8eaf0;--mute:#9aa3b5;--acc:#6ea8fe;--line:#2a2f3a;--good:#59d98e}
@media (prefers-color-scheme: light){:root{--bg:#f6f7fb;--card:#fff;--ink:#14171f;--mute:#5b6577;--acc:#2f6fed;--line:#dde1ea;--good:#1a9a52}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,Segoe UI,Roboto,sans-serif}
main{max-width:1280px;margin:0 auto;padding:24px 16px 64px}h1{font-size:30px;margin:8px 0 4px}h2{margin:36px 0 8px;font-size:22px}
p.sub{color:var(--mute);margin:0 0 16px}.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px}
table{border-collapse:collapse;width:100%}th,td{padding:6px 10px;border-bottom:1px solid var(--line);text-align:right}th:first-child,td:first-child{text-align:left}
.thumbs{display:flex;gap:8px;flex-wrap:wrap;margin:8px 0 12px}.thumbs button{border:2px solid var(--line);padding:0;border-radius:8px;overflow:hidden;background:none;cursor:pointer;width:112px;color:var(--ink)}
.thumbs button.on{border-color:var(--acc)}.thumbs img{display:block;width:100%}.thumbs span{display:block;font-size:11px;color:var(--mute);padding:2px 4px;text-align:left}
.ctrl{display:flex;gap:18px;align-items:center;flex-wrap:wrap;margin:8px 0}.ctrl label{color:var(--mute);font-size:14px}
button.btn{background:var(--card);color:var(--ink);border:1px solid var(--line);border-radius:8px;padding:6px 12px;cursor:pointer}button.btn.on{border-color:var(--acc);color:var(--acc)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:12px}.tile{background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden}
.tile .lab{padding:6px 10px;font-size:14px;display:flex;justify-content:space-between;gap:8px}.tile .lab b{font-weight:600}.tile .lab i{color:var(--mute);font-style:normal;white-space:nowrap}
.fr{width:100%;background-repeat:no-repeat;background-color:#000}.hl{outline:2px solid var(--acc);outline-offset:-2px}
.note{color:var(--mute);font-size:13px;margin-top:10px}input[type=range]{width:min(520px,90%)}
.big{display:grid;grid-template-columns:1fr 1fr;gap:12px}.big3{display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px}@media(max-width:900px){.big,.big3{grid-template-columns:1fr}}
.bar{display:grid;grid-template-columns:minmax(220px,38%) 1fr 70px;gap:10px;align-items:center;padding:3px 0;cursor:pointer;font-size:14px}.bar:hover{background:rgba(110,168,254,.08)}
.bar .t{height:16px;background:var(--line);border-radius:4px;overflow:hidden}.bar .t div{height:100%;background:var(--acc)}.bar.on .t div{background:var(--good)}.bar.pend{opacity:.55;cursor:default}.bar .v{text-align:right;font-variant-numeric:tabular-nums}
.badge{display:inline-block;font-size:11px;border:1px solid var(--line);border-radius:6px;padding:0 6px;margin-left:6px;color:var(--mute)}
</style></head><body><main>
<h1>Motion-guided frame interpolation for animation</h1>
<p class="sub">CSC490 capstone. We predict the middle frame between two animation frames. Everything on this page is computed from our own models and the published AMT weights; images are ATD-12K test frames (for class use only).</p>

<h2>Pick a triplet</h2>
<p class="sub">Twelve are a seeded random sample (4 per difficulty level, not hand-picked). Those marked HARD are the four test triplets with the lowest PSNR for our flow-guided model, shown so the failures are visible too.</p>
<div class="thumbs" id="thumbs"></div>

<h2>How close do we get to the ground truth?</h2>
<p class="sub">Each stage adds one thing. Left: the real middle frame. Middle: the stage's prediction (or its error map). Drag the stage slider, or click a bar. Bars show the PSNR on the full ATD-12K test set (2,000 triplets); the axis starts at 24 dB, so differences look larger than they are.</p>
<div class="card"><div id="chart"></div>
<div class="ctrl"><label>Stage <input type="range" id="st" min="0" max="0" step="1" value="0"> <b id="stl"></b></label><button class="btn" id="errb">Show error map instead of the prediction</button></div>
<div class="big3"><div class="tile"><div class="lab"><b>Ground truth</b></div><div class="fr" id="pgt"></div></div>
<div class="tile"><div class="lab"><b id="plab"></b><i id="pps"></i></div><div class="fr" id="ppred"></div></div>
<div class="tile"><div class="lab"><b>Error map (brighter = further from the truth)</b></div><div class="fr" id="perr"></div></div></div>
<p class="note" id="pnote"></p></div>

<h2>Results on the ATD-12K test set (2,000 triplets)</h2>
<div class="card"><table>
<tr><th>Model</th><th>PSNR (dB) &uarr;</th><th>LPIPS &darr;</th><th>Line distance &darr;</th><th>What it is</th></tr>
<tr><td>A: image-only U-Net</td><td>28.03</td><td>0.118</td><td>20.4</td><td>sees only the two frames</td></tr>
<tr><td>B: flow-guided U-Net</td><td>29.15</td><td>0.086</td><td>14.1</td><td>plus SEA-RAFT optical flow (+1.1 dB over A, 3 seeds)</td></tr>
<tr><td>AMT-S, published weights</td><td>28.88</td><td>0.0725</td><td>10.2</td><td>no animation training</td></tr>
<tr><td>AMT-S, plain fine-tune</td><td>29.33</td><td>0.0838</td><td>15.9</td><td>more accurate pixels, softer lines</td></tr>
<tr><td><b>AMT-S, fine-tune + LPIPS term</b></td><td><b>29.26</b></td><td><b>0.0585</b></td><td><b>7.7&ndash;8.3</b></td><td>better than the published model on all three, in 3 of 3 seeds</td></tr>
</table><p class="note">The last row is the best setting (mean of 3 seeds for PSNR; LPIPS 0.058; line distance 7.7, 8.2 and 8.3). &uarr; higher is better, &darr; lower is better. PSNR rewards pixel accuracy and can prefer blur, so look at the lines in the crops. These are metrics, not human judgements.</p></div>

<h2>Side-by-side comparison</h2>
<p class="sub">Each tile loops frame 1, the prediction, frame 3, the prediction. The first tile is the real middle frame.</p>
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
<p class="note">Notes: PSNR under each tile is for that single triplet. Fine-tuned AMT is trained on ATD-12K only. Published AMT: Li et al., CVPR 2023 (licence CC BY-NC 4.0). Dataset: Siyao et al., CVPR 2021. More stages (loss study, extra data, larger backbones) are added as experiments finish.</p>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent);
let cur=0,fps=3,tick=0,zoom=false,stage=0,errv=false;const W=960,H=540;
const $=id=>document.getElementById(id);
const methods=[{key:'gt',label:'Ground truth'}].concat(D.methods);
function src(n,k){return 'img/'+n+'/'+k+'.jpg'}
function style(el,roi){
  if(!zoom){el.style.aspectRatio='16/9';el.style.backgroundSize='100% 100%';el.style.backgroundPosition='0 0';return}
  const [x,y,w,h]=roi;const rw=Math.min(w,W),rh=Math.min(h,H);
  el.style.aspectRatio=(rw/rh).toFixed(3);el.style.backgroundSize=(100*W/rw)+'% '+(100*H/rh)+'%';
  el.style.backgroundPosition=(W>rw?100*Math.min(x,W-rw)/(W-rw):0)+'% '+(H>rh?100*Math.min(y,H-rh)/(H-rh):0)+'%';
}
function met(n,k){return (D.metrics[n]||{})[k]}
function progress(){
  const s=D.sel[cur],st=D.stages[stage];if(!st)return;
  $('stl').textContent=(stage+1)+' / '+D.stages.length+': '+st.label;
  [$('pgt'),$('ppred'),$('perr')].forEach(e=>style(e,s.roi));
  $('pgt').style.backgroundImage='url('+src(s.name,'gt')+')';
  $('ppred').style.backgroundImage='url('+src(s.name,errv?'err_'+st.key:st.key)+')';
  $('perr').style.backgroundImage='url('+src(s.name,'err_'+st.key)+')';
  $('plab').textContent=st.label;const p=met(s.name,st.key);$('pps').textContent=p!==undefined?p+' dB (this triplet)':'';
  $('pnote').textContent='Test-set PSNR of this stage: '+st.psnr.toFixed(2)+' dB. This triplet: '+(p!==undefined?p+' dB':'n/a')+(s.tag==='hard'?' (a hard case, chosen by the lowest PSNR of model B)':'')+'.';
  document.querySelectorAll('.bar[data-i]').forEach(b=>b.classList.toggle('on',+b.dataset.i===stage));
}
function chart(){
  const lo=24,hi=30,c=$('chart');c.innerHTML='';
  D.stages.forEach((st,i)=>{const b=document.createElement('div');b.className='bar';b.dataset.i=i;
    b.innerHTML='<span>'+(i+1)+'. '+st.label+'</span><span class="t"><div style="width:'+(100*(st.psnr-lo)/(hi-lo))+'%"></div></span><span class="v">'+st.psnr.toFixed(2)+'</span>';
    b.onclick=()=>{stage=i;$('st').value=i;progress()};c.appendChild(b)});
  D.pending.forEach(t=>{const b=document.createElement('div');b.className='bar pend';b.innerHTML='<span>'+t+'</span><span class="t"></span><span class="v">next</span>';c.appendChild(b)});
}
function build(){
  const s=D.sel[cur];$('info').textContent='level '+s.level+(s.motion?' | '+s.motion:'')+(s.tag==='hard'?' | HARD CASE':'');
  const g=$('grid');g.innerHTML='';
  methods.forEach(m=>{const t=document.createElement('div');t.className='tile';
    const p=m.key==='gt'?'':met(s.name,m.key);
    t.innerHTML='<div class="lab"><b>'+m.label+'</b><i>'+(p!==undefined&&p!==''?p+' dB':'')+'</i></div><div class="fr" data-k="'+m.key+'"></div>';g.appendChild(t)});
  document.querySelectorAll('.fr[data-k]').forEach(el=>style(el,s.roi));frame();slider();progress();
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
  const ok=met(s.name,k)!==undefined;
  $('slpred').style.backgroundImage=ok?'url('+src(s.name,k)+')':'none';
  $('slab').textContent='AMT-S, blend '+vals[i];$('spsnr').textContent=ok?met(s.name,k)+' dB':'(not rendered)';
}
D.sel.forEach((s,i)=>{const b=document.createElement('button');b.innerHTML='<img src="'+src(s.name,'gt')+'"><span>level '+s.level+(s.tag==='hard'?' HARD':'')+'</span>';
  b.onclick=()=>{cur=i;document.querySelectorAll('.thumbs button').forEach((x,j)=>x.classList.toggle('on',j===i));build()};
  if(i===0)b.classList.add('on');$('thumbs').appendChild(b)});
$('fps').oninput=e=>{fps=+e.target.value;$('fpsv').textContent=fps;clearInterval(T);T=setInterval(()=>{tick++;frame()},1000/fps)};
$('reg').onclick=e=>{zoom=!zoom;e.target.classList.toggle('on',zoom);build()};
$('al').oninput=slider;$('st').max=Math.max(D.stages.length-1,0);$('st').oninput=e=>{stage=+e.target.value;progress()};
$('errb').onclick=e=>{errv=!errv;e.target.classList.toggle('on',errv);progress()};
let T=setInterval(()=>{tick++;frame()},1000/fps);chart();build();
</script></body></html>
"""


def page(a):
    sel = jload(os.path.join(a.out, "selection.json"), [])
    methods = jload(os.path.join(a.out, "methods.json"), [])
    have = {m["key"] for m in methods}
    extra = jload(os.path.join(a.out, "extra_stages.json"), [])
    stages = [dict(key=k, label=l, psnr=p) for k, l, p in STAGES if k in have] + [dict(key=e["key"], label=e["label"], psnr=e["psnr"]) for e in extra if e["key"] in have]
    pending = ["same recipe on larger backbones: AMT-L +0.31, AMT-G +0.34 dB over published", "large motion is still unsolved: hard-case training and extra data did not help"]
    data = dict(sel=sel, methods=methods, metrics=jload(os.path.join(a.out, "metrics.json"), {}), stages=stages, pending=pending)
    order = {"baseline": 0, "ours": 1, "amt": 2}
    data["methods"].sort(key=lambda m: (order.get(m["group"], 9), [k for k, _, _ in STAGES].index(m["key"]) if m["key"] in [k for k, _, _ in STAGES] else 99, m["key"]))
    open(os.path.join(a.out, "index.html"), "w", encoding="utf-8").write(PAGE.replace("__DATA__", json.dumps(data)))
    print("wrote", os.path.join(a.out, "index.html"), f"({len(stages)} stages, {len(sel)} triplets)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for nm in ("select", "unet", "amt", "amtmodel"):
        q = sub.add_parser(nm)
        q.add_argument("out")
        q.add_argument("data")
        if nm == "select":
            q.add_argument("--per_level", type=int, default=4)
            q.add_argument("--seed", type=int, default=0)
            q.add_argument("--hard", type=int, default=0)
            q.add_argument("--csv", default=None)
        if nm == "unet":
            q.add_argument("--runs", default="runs")
        if nm in ("amt", "amtmodel"):
            q.add_argument("--amt_dir", required=True)
            q.add_argument("--ft", required=True)
            q.add_argument("--size", default="S")
        if nm == "amtmodel":
            q.add_argument("--key", required=True)
            q.add_argument("--label", required=True)
            q.add_argument("--stage_psnr", type=float, required=True)
            q.add_argument("--scale", type=float, default=1.0, help="AMT input scale (0.5 helps large motion)")
            q.add_argument("--tau", type=float, default=None, help="use --scale only for triplets whose motion proxy is at least tau")
            q.add_argument("--proxy", default="../overnight/atd_difficulty.csv")
    q = sub.add_parser("page")
    q.add_argument("out")
    a = p.parse_args()
    {"select": select, "unet": unet, "amt": amt, "amtmodel": amtmodel, "page": page}[a.cmd](a)


if __name__ == "__main__":
    main()
