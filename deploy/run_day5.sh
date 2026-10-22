#!/usr/bin/env bash
# Run ON the rented machine in tmux session "day5" (RESEARCH_LOG.md section 65): replicate the adversarial arm (adv 0.03) with seeds 1, 2 on AMT-S and one seed on AMT-L; waits for the day-3 queue.
set -uo pipefail
cd ~/csc490/rtx4900
source ../.venv/bin/activate
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=2
until grep -q "ALL DONE day3" ../logs/queue3.log 2>/dev/null; do sleep 60; done
ft() { n=$1; shift; echo "start $n $(date '+%F %T')" >> ../logs/queue5.log
       python -W ignore -u scripts/finetune_amt_gan2.py --atd_root ../atd12k_data --amt_dir ../external/AMT --out runs --bs 8 --workers 6 --loss lpips --mult 1 --lr 4e-5 --steps 30000 --adv 0.03 --name $n "$@" > ../logs/$n.log 2>&1
       echo "end $n $(date '+%F %T') exit $?" >> ../logs/queue5.log; }
ft AMT-S_gan_a003_s1 --size S --seed 1 &
ft AMT-S_gan_a003_s2 --size S --seed 2 &
ft AMT-L_gan_a003_s0 --size L --seed 0 &
wait
echo "ALL DONE day5 $(date '+%F %T')" >> ../logs/queue5.log
