import argparse
import os
import sys

import cv2
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SEA_ROOT = os.path.join(REPO_ROOT, "models", "SEA-RAFT")
CORE_ROOT = os.path.join(SEA_ROOT, "core")

sys.path.insert(0, SEA_ROOT)
sys.path.insert(0, CORE_ROOT)

from config.parser import parse_args
from raft import RAFT
from utils.flow_viz import flow_to_image


def make_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", type=str, default=os.path.join(SEA_ROOT, "config", "eval", "spring-M.json"))
    parser.add_argument("--url", type=str, default="MemorySlices/Tartan-C-T-TSKH-spring540x960-M")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--out_dir", type=str, default=os.path.join(SEA_ROOT, "custom"))
    return parse_args(parser)


@torch.no_grad()
def main():
    args = make_args()
    device = torch.device(args.device)

    model = RAFT.from_pretrained(args.url, args=args)
    model.to(device)
    model.eval()

    image1_path = os.path.join(SEA_ROOT, "custom", "image1.jpg")
    image2_path = os.path.join(SEA_ROOT, "custom", "image2.jpg")

    if not os.path.exists(image1_path) or not os.path.exists(image2_path):
        raise FileNotFoundError(f"Expected sample images in {SEA_ROOT}/custom")

    image1 = cv2.imread(image1_path)
    image2 = cv2.imread(image2_path)
    if image1 is None or image2 is None:
        raise OSError(f"Could not read sample images from {os.path.join(SEA_ROOT, 'custom')}")
    image1 = cv2.cvtColor(image1, cv2.COLOR_BGR2RGB)
    image2 = cv2.cvtColor(image2, cv2.COLOR_BGR2RGB)

    image1_t = torch.tensor(image1, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(device)
    image2_t = torch.tensor(image2, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(device)

    output = model(image1_t, image2_t, iters=args.iters, test_mode=True)
    flow = output["flow"][-1][0].detach().cpu().numpy().transpose(1, 2, 0)

    flow_vis = flow_to_image(flow, convert_to_bgr=True)
    os.makedirs(args.out_dir, exist_ok=True)
    output_path = os.path.join(args.out_dir, "flow.jpg")
    if not cv2.imwrite(output_path, flow_vis):
        raise OSError(f"Could not write flow visualization to {output_path}")

    print(f"SEA-RAFT smoke test complete.")
    print(f"Saved flow visualization to: {output_path}")
    print(f"Output flow shape: {flow.shape}")


if __name__ == "__main__":
    main()
