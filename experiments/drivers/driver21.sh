# section 75 round 6 (RESEARCH_LOG.md): larger-crop recipe on AMT-L (crop 512) and AMT-G (crop 384; crop 512 does not fit 32 GB), one job at a time. Run from the repository root with Git Bash.
cd c:/Users/Adriana/Documents/School/CSC490/rtx4900
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
PY=./.venv/Scripts/python.exe
L=../overnight
run() { # name size crop
  $PY -W ignore -u scripts/finetune_amt_gan2.py --atd_root ../atd12k_data --amt_dir models/AMT --size $2 --out runs --steps 30000 --lr 4e-5 --loss lpips --mult 1 --workers 4 --name $1 --bs 8 --crop $3 --seed 0 > $L/$1.log 2>&1
  grep -q "^best val PSNR" $L/$1.log || { echo "$1 TRAINING FAILED $(date '+%F %T')" >> $L/queue21.log; return; }
  mkdir -p ../diag_e75_$1
  $PY -W ignore -I scripts/diagnostics/scale_blend.py ../atd12k_data --amt_dir models/AMT --size $2 --proxy ../overnight/atd_difficulty.csv --ckpts $1=runs/$1/last.pth --out ../diag_e75_$1 > ../diag_e75_$1/log_eval.txt 2>&1
  echo "$1 eval done $(date '+%F %T')" >> $L/queue21.log
}
run AMT-L_crop512 L 512
run AMT-G_crop384 G 384
echo "ALL DONE 21 $(date '+%F %T')" >> $L/queue21.log
