# section 75 round 5 (RESEARCH_LOG.md): crop 512 replications and the pixel-volume control, one training job at a time (crop 512 needs 17.7 GB of the 32 GB card). Run from the repository root with Git Bash.
cd c:/Users/Adriana/Documents/School/CSC490/rtx4900
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
PY=./.venv/Scripts/python.exe
L=../overnight
BASE="-W ignore -u scripts/finetune_amt_gan2.py --atd_root ../atd12k_data --amt_dir models/AMT --size S --out runs --steps 30000 --lr 4e-5 --loss lpips --mult 1 --workers 4"
EV="-W ignore -I scripts/diagnostics/scale_blend.py ../atd12k_data --amt_dir models/AMT --proxy ../overnight/atd_difficulty.csv"
run() { # name bs crop seed
  $PY $BASE --name AMT-S_$1 --bs $2 --crop $3 --seed $4 > $L/AMT-S_$1.log 2>&1
  grep -q "^best val PSNR" $L/AMT-S_$1.log || { echo "$1 TRAINING FAILED $(date '+%F %T')" >> $L/queue20.log; return; }
  mkdir -p ../diag_e75_$1; $PY $EV --ckpts $1=runs/AMT-S_$1/last.pth --out ../diag_e75_$1 > ../diag_e75_$1/log_eval.txt 2>&1
  echo "$1 eval done $(date '+%F %T')" >> $L/queue20.log
}
run crop512_s1 8 512 1
run crop512_s2 8 512 2
run bs32c256 32 256 0
echo "ALL DONE 20 $(date '+%F %T')" >> $L/queue20.log
