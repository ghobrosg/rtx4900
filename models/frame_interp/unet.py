import torch
import torch.nn as nn
import torch.nn.functional as F


def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """Shared generator backbone. The ONLY difference between Model A and B is
    in_ch (first conv): A=6 (I0,I1), B=16 (I0,I1,F01,F10,warp0,warp1)."""

    def __init__(self, in_ch, out_ch=3, chs=(64, 128, 256, 512)):
        super().__init__()
        self.enc = nn.ModuleList()
        c = in_ch
        for ch in chs:
            self.enc.append(block(c, ch))
            c = ch
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for ch in reversed(chs[:-1]):
            self.up.append(nn.ConvTranspose2d(c, ch, 2, stride=2))
            self.dec.append(block(2 * ch, ch))
            c = ch
        self.head = nn.Conv2d(c, out_ch, 1)

    def forward(self, x):
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x)
            if i < len(self.enc) - 1:
                skips.append(x)
                x = F.max_pool2d(x, 2)
        for up, dec in zip(self.up, self.dec):
            x = up(x)
            x = dec(torch.cat([x, skips.pop()], dim=1))
        return self.head(x)
