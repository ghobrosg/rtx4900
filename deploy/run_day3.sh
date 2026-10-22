#!/usr/bin/env bash
# Run ON the rented machine in tmux session "day3" (RESEARCH_LOG.md section 57): the validation-chosen AMT-S setting (lr 4e-5, 30,000 steps, LPIPS x1) on AMT-L and AMT-G (seed 0), and a third seed
# of the earlier AMT-L / AMT-G LPIPS runs (lr 2e-5, 15,000 steps, seed 2); four jobs in parallel on the one GPU, then one evaluation.
set -uo pipefail
cd ~/csc490/rtx4900
source ../.venv/bin/activate
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=2
ATD=../atd12k_data
AMT=../external/AMT
ft() { n=$1; shift; echo "start $n $(date '+%F %T')" >> ../logs/queue3.log
       python -W ignore -u scripts/finetune_amt.py --atd_root $ATD --amt_dir $AMT --out runs --bs 8 --workers 6 --loss lpips --mult 1 --name $n "$@" > ../logs/$n.log 2>&1
       echo "end $n $(date '+%F %T') exit $?" >> ../logs/queue3.log; }
ft AMT-L_head_s0 --size L --seed 0 --lr 4e-5 --steps 30000 &
ft AMT-G_head_s0 --size G --seed 0 --lr 4e-5 --steps 30000 &
ft AMT-L_lpips_s2 --size L --seed 2 --lr 2e-5 --steps 15000 &
ft AMT-G_lpips_s2 --size G --seed 2 --lr 2e-5 --steps 15000 &
wait
FT=""
for z in L G; do
  for s in 0 1 2; do FT="$FT AMT-${z}_lpips_s$s=$z:runs/AMT-${z}_lpips_s$s/last.pth"; done
  FT="$FT AMT-${z}_head_s0=$z:runs/AMT-${z}_head_s0/last.pth"
done
python -W ignore -I scripts/diagnostics/external_baselines.py $ATD --amt_dir $AMT --models L,G --ft $FT --out ../logs/eval_day3 > ../logs/eval_day3.log 2>&1
echo "ALL DONE day3 $(date '+%F %T')" >> ../logs/queue3.log
