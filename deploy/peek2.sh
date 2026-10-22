#!/usr/bin/env bash
# Run on the rented machine: day-3 queue events and the last line of each day-3 job
cat ~/csc490/logs/queue3.log
for n in AMT-L_head_s0 AMT-G_head_s0 AMT-L_lpips_s2 AMT-G_lpips_s2; do echo "== $n: $(tail -n 1 ~/csc490/logs/$n.log | cut -c1-110)"; done
date
