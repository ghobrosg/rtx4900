"""Side-by-side crops of the progression for hard triplets (visual check for section 62)."""
import cv2
import numpy as np

S = "c:/Users/Adriana/Documents/School/CSC490/showcase2/img"
keys = [("gt", "ground truth"), ("amt_a0", "published"), ("amt_a100", "plain"), ("amt_head", "LPIPS"), ("amt_gan_a001", "adv 0.01"), ("amt_gan_a003", "adv 0.03")]
rows = []
for n in ("Japan_v2_1_003839_s2", "Disney_v4_20_044383_s2", "Disney_v4_12_000318_s2"):
    ims = []
    for k, lab in keys:
        im = cv2.imread(f"{S}/{n}/{k}.jpg")
        im = cv2.resize(im, (480, 270))
        cv2.putText(im, lab, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        ims.append(im)
    rows.append(np.hstack(ims[:3]))
    rows.append(np.hstack(ims[3:]))
cv2.imwrite("c:/Users/Adriana/Documents/School/CSC490/diag_eval3/montage.jpg", np.vstack(rows))
