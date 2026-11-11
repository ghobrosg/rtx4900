# section 82 (RESEARCH_LOG.md): sketch-reading AMT-S, started when the RIFE control run (driver25) has finished, so the 32 GB card is not oversubscribed. Run from the repository root with Git Bash.
cd c:/Users/Adriana/Documents/School/CSC490/rtx4900
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
PY=./.venv/Scripts/python.exe
L=../overnight
until grep -q "^best val PSNR" $L/RIFE426_base.log 2>/dev/null; do sleep 60; done
$PY -W ignore -u scripts/finetune_amt_sketch.py --atd_root ../atd12k_data --amt_dir models/AMT --init runs/AMT-S_crop512/last.pth --name AMT-S_sketch --steps 20000 --bs 8 --crop 384 --lr 2e-5 --seed 0 --workers 6 > $L/AMT-S_sketch.log 2>&1
echo "sketch training done $(date '+%F %T')" >> $L/queue26.log
