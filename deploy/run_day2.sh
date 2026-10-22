#!/usr/bin/env bash
# Run ON the rented machine in tmux session "day2": waits for the day-1 queue, then fine-tunes AMT-L and AMT-G with the LPIPS term (RESEARCH_LOG.md section 51),
# two seeds each, two lanes in parallel, then one evaluation of everything (published, base seeds, LPIPS seeds) on the full ATD-12K test set.
set -uo pipefail
cd ~/csc490/rtx4900
source ../.venv/bin/activate
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=2
until grep -q "ALL DONE day1" ../logs/queue.log 2>/dev/null; do sleep 60; done
ATD=../atd12k_data
AMT=../external/AMT
ft() { n=$1; shift; echo "start $n $(date '+%F %T')" >> ../logs/queue2.log
       python -W ignore -u scripts/finetune_amt.py --atd_root $ATD --amt_dir $AMT --out runs --bs 8 --lr 2e-5 --workers 8 --steps 15000 --loss lpips --mult 1 --name $n "$@" > ../logs/$n.log 2>&1
       echo "end $n $(date '+%F %T') exit $?" >> ../logs/queue2.log; }
( ft AMT-L_lpips_s0 --size L --seed 0; ft AMT-L_lpips_s1 --size L --seed 1 ) &
( ft AMT-G_lpips_s0 --size G --seed 0; ft AMT-G_lpips_s1 --size G --seed 1 ) &
wait
FT=""
for z in L G; do
  for s in 0 1 2; do FT="$FT AMT-${z}_base_s$s=$z:runs/AMT-${z}_base_s$s/last.pth"; done
  for s in 0 1; do FT="$FT AMT-${z}_lpips_s$s=$z:runs/AMT-${z}_lpips_s$s/last.pth"; done
done
python -W ignore -I scripts/diagnostics/external_baselines.py $ATD --amt_dir $AMT --models L,G --ft $FT --out ../logs/eval_day2 > ../logs/eval_day2.log 2>&1
echo "ALL DONE day2 $(date '+%F %T')" >> ../logs/queue2.log
