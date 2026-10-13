import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def read_list(root, name):
    with open(os.path.join(root, name)) as f:
        return [l.strip() for l in f if l.strip()]


def split_ids(root, n_val=2000):
    """Hold out the tail of the train list for validation; test list stays untouched."""
    ids = read_list(root, "tri_trainlist.txt")
    return ids[:-n_val], ids[-n_val:]


def load_rgb(path):
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    return torch.from_numpy(img).permute(2, 0, 1).float() / 255.0


def flow_path(cache, tid):
    return os.path.join(cache, tid, "flow.npy")


def unc_path(cache, tid):
    """float16 2xHxW [log_b01, log_b10]; only written by cache_flows.py --unc."""
    return os.path.join(cache, tid, "unc.npy")


class Vimeo(Dataset):
    """Triplet (I0, I_1/2, I1) with cached float16 flows [F01, F10] (4xHxW)."""

    def __init__(self, root, cache, ids, train, crop=(256, 256)):
        self.root, self.cache, self.ids, self.train, self.crop = root, cache, ids, train, crop

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        tid = self.ids[i]
        d = os.path.join(self.root, "sequences", tid)
        i0, gt, i1 = (load_rgb(os.path.join(d, f"im{k}.png")) for k in (1, 2, 3))
        fl = torch.from_numpy(np.load(flow_path(self.cache, tid)).astype(np.float32))
        f01, f10 = fl[:2], fl[2:]
        if self.train:
            i0, gt, i1, f01, f10 = augment(i0, gt, i1, f01, f10, self.crop)
        return dict(i0=i0, i1=i1, gt=gt, f01=f01, f10=f10)


def augment(i0, gt, i1, f01, f10, crop):
    _, H, W = i0.shape
    ch, cw = crop
    y, x = random.randint(0, H - ch), random.randint(0, W - cw)
    i0, gt, i1, f01, f10 = (t[:, y : y + ch, x : x + cw] for t in (i0, gt, i1, f01, f10))
    if random.random() < 0.5:  # horizontal flip: negate u
        i0, gt, i1, f01, f10 = (t.flip(-1) for t in (i0, gt, i1, f01, f10))
        f01, f10 = f01 * torch.tensor([-1.0, 1.0]).view(2, 1, 1), f10 * torch.tensor([-1.0, 1.0]).view(2, 1, 1)
    if random.random() < 0.5:  # vertical flip: negate v
        i0, gt, i1, f01, f10 = (t.flip(-2) for t in (i0, gt, i1, f01, f10))
        f01, f10 = f01 * torch.tensor([1.0, -1.0]).view(2, 1, 1), f10 * torch.tensor([1.0, -1.0]).view(2, 1, 1)
    if random.random() < 0.5:  # temporal reversal: swap endpoints and flows
        i0, i1, f01, f10 = i1, i0, f10, f01
    return i0, gt, i1, f01, f10
