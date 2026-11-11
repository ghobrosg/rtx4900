# section 80 (RESEARCH_LOG.md): RIFE 4.26 with our recipe (RF1, LPIPS) and the control without the perceptual term (RF2), side by side. Run from the repository root with Git Bash.
cd c:/Users/Adriana/Documents/School/CSC490/rtx4900
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
PY=./.venv/Scripts/python.exe
L=../overnight
B="-W ignore -u scripts/finetune_rife.py --atd_root ../atd12k_data --amt_dir models/AMT --rife_dir ../external_dl/rife_v426 --steps 30000 --bs 8 --crop 512 --lr 4e-5 --seed 0 --workers 4"
$PY $B --name RIFE426_lpips --loss lpips > $L/RIFE426_lpips.log 2>&1 &
$PY $B --name RIFE426_base --loss base > $L/RIFE426_base.log 2>&1 &
wait
echo "ALL DONE 25 $(date '+%F %T')" >> $L/queue25.log
