#!/usr/bin/env bash
# Run ON the rented machine in tmux session "day4" (RESEARCH_LOG.md section 62): adversarial (PatchGAN) term on top of the LPIPS recipe, AMT-S, two weights; waits for the day-3 queue.
set -uo pipefail
cd ~/csc490/rtx4900
source ../.venv/bin/activate
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=2
until grep -q "ALL DONE day3" ../logs/queue3.log 2>/dev/null; do sleep 60; done
ft() { n=$1; shift; echo "start $n $(date '+%F %T')" >> ../logs/queue4.log
       python -W ignore -u scripts/finetune_amt_gan.py --atd_root ../atd12k_data --amt_dir ../external/AMT --out runs --bs 8 --workers 6 --size S --loss lpips --mult 1 --lr 4e-5 --steps 30000 --seed 0 --name $n "$@" > ../logs/$n.log 2>&1
       echo "end $n $(date '+%F %T') exit $?" >> ../logs/queue4.log; }
ft AMT-S_gan_a001 --adv 0.01 &
ft AMT-S_gan_a003 --adv 0.03 &
wait
echo "ALL DONE day4 $(date '+%F %T')" >> ../logs/queue4.log
