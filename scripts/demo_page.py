"""Builds the local demo page (RESEARCH_LOG.md section 72): index.html next to the videos written by demo_interpolate.py. No server needed (open the file in a browser).
Three synchronised players: the half-rate input, our interpolated video (x2 or x4, with the SHARPNESS slider that selects the weight setting) and the real full-rate clip for reference. Controls: play / pause, speed (slow motion
shows differences best), x2 / x4. The PSNR table is read from the log of demo_interpolate.py.
usage: python -I scripts/demo_page.py DEMO_DIR LOG_FILE
"""
import os
import re
import sys

PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Frame-rate multiplier with a sharpness slider</title>
<style>
:root{--bg:#0f1115;--card:#171a21;--ink:#e8eaf0;--mute:#9aa3b5;--acc:#6ea8fe;--line:#2a2f3a}
@media (prefers-color-scheme: light){:root{--bg:#f6f7fb;--card:#fff;--ink:#14171f;--mute:#5b6577;--acc:#2f6fed;--line:#dde1ea}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,Segoe UI,Roboto,sans-serif}
main{max-width:1500px;margin:0 auto;padding:20px 16px 50px}h1{font-size:28px;margin:6px 0 4px}p.sub{color:var(--mute);margin:0 0 14px}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}@media(max-width:1000px){.grid{grid-template-columns:1fr}}
.tile{background:var(--card);border:1px solid var(--line);border-radius:12px;overflow:hidden}.tile video{width:100%;display:block;background:#000}
.lab{padding:8px 12px;display:flex;justify-content:space-between;gap:8px;font-size:15px}.lab i{color:var(--mute);font-style:normal}
.ctrl{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px;margin:14px 0;display:flex;gap:22px;align-items:center;flex-wrap:wrap}
button,select{background:var(--card);color:var(--ink);border:1px solid var(--line);border-radius:8px;padding:8px 14px;font-size:15px;cursor:pointer}button.on{border-color:var(--acc);color:var(--acc)}
input[type=range]{width:min(360px,80vw)}.mute{color:var(--mute);font-size:14px}table{border-collapse:collapse}th,td{padding:4px 12px;border-bottom:1px solid var(--line);text-align:right}th:first-child,td:first-child{text-align:left}
</style></head><body><main>
<h1>Frame-rate multiplier with a sharpness slider</h1>
<p class="sub">A real animation clip drawn on ones (every frame is a new drawing), reduced to half its frames; our AMT-S fine-tune fills the missing frames (x2) or builds three new frames between each pair (x4). Pause and use slow motion to see the differences.</p>
<div class="ctrl">
<button id="play">Play</button>
<label>speed <select id="speed"><option value="1">1x</option><option value="0.5" selected>0.5x</option><option value="0.25">0.25x</option><option value="0.1">0.1x</option></select></label>
<span>frame rate: <button id="x2" class="on">x2 (12 to 24 fps)</button> <button id="x4">x4 (12 to 48 fps)</button></span>
<span>sharpness <input type="range" id="alpha" min="0" max="4" step="1" value="0"> <b id="alab">smooth (perceptual term)</b></span>
</div>
<div class="grid">
<div class="tile"><video id="v0" muted loop playsinline src="input_half_rate.mp4"></video><div class="lab"><b>input</b><i>half rate, 12 fps</i></div></div>
<div class="tile"><video id="v1" muted loop playsinline src="x2_alpha0.mp4"></video><div class="lab"><b>ours</b><i id="olab"></i></div></div>
<div class="tile"><video id="v2" muted loop playsinline src="real_full_rate.mp4"></video><div class="lab"><b>real clip</b><i>24 fps, for reference</i></div></div>
</div>
<div class="ctrl"><div><b>How close are the new frames to the real dropped frames?</b> (PSNR, higher is better; x2 only, because only then the real frames exist)
<table><tr><th>setting</th><th>PSNR (dB)</th></tr>__TABLE__</table>
<p class="mute">The slider moves the network weights between two evaluated models (smooth = perceptual-term fine-tune, sharp = with the adversarial term). Intermediate positions are weight interpolation and were not evaluated separately.
In the rating pilot people were mixed about the sharp end; metrics prefer it. Clip from the Sakuga mirror (coursework only); do not publish.</p></div></div>
<script>
const AL=[0,0.25,0.5,0.75,1], NAME=['smooth (perceptual term)','mostly smooth','halfway','mostly sharp','sharp (adversarial term)'];
const vs=[...document.querySelectorAll('video')];let fac=2,idx=0,playing=false;
function src(){return 'x'+fac+'_alpha'+AL[idx]+'.mp4'}
function setOurs(){const v=vs[1],t=v.currentTime,wasPlaying=!v.paused;v.src=src();v.onloadedmetadata=()=>{v.currentTime=t;if(wasPlaying)v.play()};document.getElementById('olab').textContent='x'+fac+', '+(12*fac)+' fps, '+NAME[idx];document.getElementById('alab').textContent=NAME[idx]}
document.getElementById('alpha').oninput=e=>{idx=+e.target.value;setOurs()};
document.getElementById('x2').onclick=()=>{fac=2;document.getElementById('x2').className='on';document.getElementById('x4').className='';setOurs()};
document.getElementById('x4').onclick=()=>{fac=4;document.getElementById('x4').className='on';document.getElementById('x2').className='';setOurs()};
document.getElementById('speed').onchange=e=>vs.forEach(v=>v.playbackRate=+e.target.value);
document.getElementById('play').onclick=()=>{playing=!playing;document.getElementById('play').textContent=playing?'Pause':'Play';vs.forEach(v=>{v.playbackRate=+document.getElementById('speed').value;if(playing){v.currentTime=vs[0].currentTime;v.play()}else v.pause()})};
vs[0].onended=()=>{};vs[0].ontimeupdate=()=>{if(playing){for(const v of vs.slice(1)){if(Math.abs(v.currentTime-vs[0].currentTime)>0.15)v.currentTime=vs[0].currentTime}}};
vs.forEach(v=>{v.preload='auto';v.playbackRate=0.5;v.addEventListener('loadeddata',()=>{if(v.paused&&v.currentTime===0)v.currentTime=0.01})});setOurs();
</script></main></body></html>
"""


def main():
    d, log = sys.argv[1], sys.argv[2]
    rows = []
    for line in open(log, encoding="utf-8", errors="ignore"):
        m = re.match(r"alpha ([0-9.]+): x2 new frames PSNR vs the real dropped frames ([0-9.]+) dB", line)
        if m:
            rows.append((f"ours, sharpness {float(m.group(1)):g}", m.group(2)))
        m = re.match(r"frame average \(naive doubler\): new frames PSNR ([0-9.]+) dB", line)
        if m:
            rows.append(("naive frame average (no motion)", m.group(1)))
    table = "".join(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in rows)
    open(os.path.join(d, "index.html"), "w", encoding="utf-8").write(PAGE.replace("__TABLE__", table))
    print("wrote", os.path.join(d, "index.html"), "with", len(rows), "table rows")


if __name__ == "__main__":
    main()
