#!/usr/bin/env bash
# Run on the rented machine: progress of MoG setup, ToonCrafter stage 1 and the day-5 jobs
echo "--- mog setup"; tail -n 6 ~/csc490/logs/mog_setup.log | cut -c1-160
for d in toon_out_test2 toon_out_train_a toon_out_train_b; do echo "$d: $(ls ~/csc490/$d 2>/dev/null | grep -v _tmp | wc -l) triplets"; done
for n in AMT-S_gan_a003_s1 AMT-S_gan_a003_s2 AMT-L_gan_a003_s0; do echo "$n: $(tail -n 1 ~/csc490/logs/$n.log | cut -c1-100)"; done
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
date
