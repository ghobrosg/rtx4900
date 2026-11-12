"""Save the Anime2Sketch sketch of a test triplet's middle frame at ToonCrafter's 512x320 crop (figures only; same code path as toon_sketch.py).
Runs in the ToonCrafter venv. usage: python -I scripts/diagnostics/save_a2s_sketch.py ATD12K_DATA --a2s DIR --name TRIPLET --out OUT.png"""
import argparse, functools, os, sys
import cv2, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torchvision import transforms
p = argparse.ArgumentParser(); p.add_argument("data"); p.add_argument("--a2s", required=True); p.add_argument("--name", required=True); p.add_argument("--out", required=True)
a = p.parse_args()
sys.path.insert(0, os.path.abspath(a.a2s))
from model import UnetGenerator
net = UnetGenerator(3, 1, 8, 64, norm_layer=functools.partial(nn.InstanceNorm2d, affine=False, track_running_stats=False))
net.load_state_dict({k.replace("module.", ""): v for k, v in torch.load(os.path.join(a.a2s, "sketch_extractor.pth"), map_location="cpu", weights_only=True).items()})
net = net.cuda().eval()
img = cv2.cvtColor(cv2.imread(os.path.join(a.data, "datasets", "test_2k_540p", a.name, "frame2.png"))[..., :3], cv2.COLOR_BGR2RGB)
x = torch.from_numpy(img).permute(2, 0, 1).float()[None].cuda() / 255.0
with torch.no_grad():
    y = (net(F.interpolate(x, size=(512, 1024), mode="bicubic", align_corners=False) * 2 - 1) + 1) / 2
g = F.interpolate(y, size=img.shape[:2], mode="bilinear", align_corners=False)[0].clamp(0, 1).cpu()
g = transforms.CenterCrop((320, 512))(transforms.Resize(320)(g))[0].numpy()
cv2.imwrite(a.out, (g * 255 + 0.5).astype(np.uint8))
print("saved", a.out)
