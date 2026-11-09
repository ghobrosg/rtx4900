# section 75 round 4 (RESEARCH_LOG.md): crop-size controls and replications, two lanes (memory: two jobs of about 10-17 GB on a 32 GB card). Run from the repository root with Git Bash.
cd c:/Users/Adriana/Documents/School/CSC490/rtx4900
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
PY=./.venv/Scripts/python.exe
L=../overnight
BASE="-W ignore -u scripts/finetune_amt_gan2.py --atd_root ../atd12k_data --amt_dir models/AMT --size S --out runs --steps 30000 --lr 4e-5 --loss lpips --mult 1 --workers 3"
EV="-W ignore -I scripts/diagnostics/scale_blend.py ../atd12k_data --amt_dir models/AMT --proxy ../overnight/atd_difficulty.csv"
ev() { mkdir -p ../diag_e75_$1; $PY $EV --ckpts $1=runs/AMT-S_$2/last.pth --out ../diag_e75_$1 > ../diag_e75_$1/log_eval.txt 2>&1; echo "$1 eval done $(date '+%F %T')" >> $L/queue18.log; }
laneA() {
  $PY $BASE --name AMT-S_bs18c256 --bs 18 --crop 256 --seed 0 > $L/AMT-S_bs18c256.log 2>&1; ev bs18c256 bs18c256
  $PY $BASE --name AMT-S_crop384_s2 --bs 8 --crop 384 --seed 2 > $L/AMT-S_crop384_s2.log 2>&1; ev crop384_s2 crop384_s2
  ev head_s1 head_s1; ev head_s2 head_s2
}
laneB() {
  $PY $BASE --name AMT-S_crop384_s1 --bs 8 --crop 384 --seed 1 > $L/AMT-S_crop384_s1.log 2>&1; ev crop384_s1 crop384_s1
  $PY $BASE --name AMT-S_crop512 --bs 8 --crop 512 --seed 0 > $L/AMT-S_crop512.log 2>&1; ev crop512 crop512
}
laneA & laneB &
wait
echo "ALL DONE 18 $(date '+%F %T')" >> $L/queue18.log
