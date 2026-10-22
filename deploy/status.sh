#!/usr/bin/env bash
# Run on the rented machine (or: ssh ... 'bash -s' < status.sh). Shows the queue log, the latest line of every active log, and GPU use.
cd ~/csc490/logs 2>/dev/null || exit 1
echo "--- queue"; tail -n 6 queue.log 2>/dev/null
echo "--- latest per run"
for f in AMT-*_base_s*.log; do
  [ -f "$f" ] || continue
  echo "$f: $(grep -E 'val PSNR|steps/s|best val' "$f" | tail -n 1 | cut -c1-100)"
done
echo "--- gpu"; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
