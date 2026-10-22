"""ATD-12K triplets for animation-stage training (RESEARCH_LOG.md section 25).

Layout (authors' atd_12k.zip, extracted): <root>/datasets/train_10k/<triplet>/frame{1,2,3}.jpg (1920x1080).
The training frames have several resolutions and aspect ratios (6,154 of the 10,000 are 1920x1080; the rest range from 1216x720 to about 1912x1440).
Every frame is scaled (area) so that its height is 540 px with the aspect ratio kept, which gives exactly the test set's 960x540 for 1080p frames; then
(training) frames are randomly cropped, flipped and temporally reversed exactly like the Vimeo loader without flows.
"""
import os

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .vimeo90k import augment_images


def triplet_names(root, split="train_10k"):
    return sorted(os.listdir(os.path.join(root, "datasets", split)))


def split_atd(root, n_val=500):
    """Training triplets and a deterministic validation subset (every len/n_val-th triplet of the sorted list)."""
    names = triplet_names(root)
    step = max(len(names) // n_val, 1)
    val = names[::step][:n_val]
    vs = set(val)
    return [n for n in names if n not in vs], val


class Atd12k(Dataset):
    def __init__(self, root, names, train, crop=256, height=540, split="train_10k", dir=None, hard=None):
        # dir: folder that directly contains <name>/frame{1,2,3}.jpg (used for the Sakuga triplets); hard: optional per-triplet 0/1 flags returned with every item
        self.dir = dir if dir is not None else os.path.join(root, "datasets", split)
        self.names, self.train, self.crop, self.height, self.hard = names, train, crop, height, hard

    def __len__(self):
        return len(self.names)

    def _load(self, name, k):
        a = cv2.imread(os.path.join(self.dir, name, f"frame{k}.jpg"))
        if a.shape[0] != self.height:
            w = int(round(a.shape[1] * self.height / a.shape[0]))
            a = cv2.resize(a, (w, self.height), interpolation=cv2.INTER_AREA)
        # .contiguous() copies out of numpy-owned memory (needed for DataLoader collation, whose shared-memory resize fails otherwise)
        return torch.from_numpy(cv2.cvtColor(a, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0).permute(2, 0, 1).contiguous()

    def __getitem__(self, i):
        n = self.names[i]
        i0, gt, i1 = (self._load(n, k) for k in (1, 2, 3))
        if self.train:
            i0, gt, i1 = augment_images(i0, gt, i1, (self.crop, self.crop))
        out = dict(i0=i0, i1=i1, gt=gt)
        if self.hard is not None:
            out["hard"] = torch.tensor(float(self.hard[i]))
        return out
