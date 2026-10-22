#!/usr/bin/env bash
# Run ON the rented machine inside tmux: bash ~/csc490/rtx4900/deploy/run_day1.sh
# Day-1 jobs (RESEARCH_LOG.md section 47): the base loss (Charbonnier + ternary) on AMT-S, AMT-L and AMT-G, three seeds each, 15,000 steps, same settings as the local
# AMT-S_atd run, then one evaluation of everything on the full ATD-12K test set. Three lanes run in parallel on the one GPU.
set -uo pipefail
cd ~/csc490/rtx4900
source ../.venv/bin/activate
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
# The container is limited to 32 vCPUs but nproc reports the host's 256 cores, so every library spawns 256 threads and three jobs thrash. Cap the thread pools.
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=2
ATD=../atd12k_data
AMT=../external/AMT
ft() { n=$1; shift; echo "start $n $(date '+%F %T')" >> ../logs/queue.log
       python -W ignore -u scripts/finetune_amt.py --atd_root $ATD --amt_dir $AMT --out runs --bs 8 --lr 2e-5 --workers 8 --steps 15000 --name $n "$@" > ../logs/$n.log 2>&1
       echo "end $n $(date '+%F %T') exit $?" >> ../logs/queue.log; }
( for s in 0 1 2; do ft AMT-S_base_s$s --size S --seed $s; done ) &
( for s in 0 1 2; do ft AMT-L_base_s$s --size L --seed $s; done ) &
( for s in 0 1 2; do ft AMT-G_base_s$s --size G --seed $s; done ) &
wait
FT=""
for z in S L G; do for s in 0 1 2; do FT="$FT AMT-${z}_base_s$s=$z:runs/AMT-${z}_base_s$s/last.pth"; done; done
python -W ignore -I scripts/diagnostics/external_baselines.py $ATD --amt_dir $AMT --models S,L,G --ft $FT --out ../logs/eval_day1 > ../logs/eval_day1.log 2>&1
echo "ALL DONE day1 $(date '+%F %T')" >> ../logs/queue.log
