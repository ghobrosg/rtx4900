"""Average the weights of several fine-tuned checkpoints (RESEARCH_LOG.md section 64, S2). usage: python -I scripts/make_soup.py OUT.pth CKPT1 CKPT2 ..."""
import sys

import torch

out, cks = sys.argv[1], sys.argv[2:]
sds = [torch.load(c, map_location="cpu", weights_only=True) for c in cks]
avg = {k: (sum(sd[k].float() for sd in sds) / len(sds)).to(sds[0][k].dtype) if sds[0][k].is_floating_point() else sds[0][k] for k in sds[0]}
torch.save(avg, out)
print("averaged", len(cks), "checkpoints ->", out)
