# section 82 version 2 (RESEARCH_LOG.md): sketch-reading AMT-S with a separate, faster-learning sketch path, crop 512; starts when the RIFE recipe run (driver25) has finished. Run from the repository root with Git Bash.
cd c:/Users/Adriana/Documents/School/CSC490/rtx4900
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
PY=./.venv/Scripts/python.exe
L=../overnight
until grep -q "^best val PSNR" $L/RIFE426_lpips.log 2>/dev/null; do sleep 60; done
$PY -W ignore -u scripts/finetune_amt_sketch.py --atd_root ../atd12k_data --amt_dir models/AMT --init runs/AMT-S_crop512/last.pth --name AMT-S_sketch2 --steps 20000 --bs 8 --crop 512 --lr 2e-5 --sketch_lr 1e-3 --seed 0 --workers 6 > $L/AMT-S_sketch2.log 2>&1
if grep -q "^best val PSNR" $L/AMT-S_sketch2.log; then
  mkdir -p ../diag_e85
  $PY -W ignore -I scripts/diagnostics/sketch_amt_eval.py ../atd12k_data --amt_dir models/AMT --ckpt runs/AMT-S_sketch2/best.pth --ref_ckpt runs/AMT-S_crop512/last.pth --out ../diag_e85 > ../diag_e85/log.txt 2>&1
  echo "sketch2 eval done $(date '+%F %T')" >> $L/queue27.log
else echo "sketch2 TRAINING FAILED $(date '+%F %T')" >> $L/queue27.log; fi
