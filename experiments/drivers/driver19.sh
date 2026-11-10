# section 75 round 4: crop 512 rerun, started only after crop 384 seed 2 has finished (two jobs together exceeded the 32 GB card and slowed both to a third of their speed). Run from the repository root with Git Bash.
cd c:/Users/Adriana/Documents/School/CSC490/rtx4900
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
PY=./.venv/Scripts/python.exe
L=../overnight
until grep -q "^best val PSNR" $L/AMT-S_crop384_s2.log 2>/dev/null; do sleep 60; done
$PY -W ignore -u scripts/finetune_amt_gan2.py --atd_root ../atd12k_data --amt_dir models/AMT --size S --out runs --steps 30000 --lr 4e-5 --loss lpips --mult 1 --workers 3 --name AMT-S_crop512 --bs 8 --crop 512 --seed 0 > $L/AMT-S_crop512.log 2>&1
mkdir -p ../diag_e75_crop512
$PY -W ignore -I scripts/diagnostics/scale_blend.py ../atd12k_data --amt_dir models/AMT --proxy ../overnight/atd_difficulty.csv --ckpts crop512=runs/AMT-S_crop512/last.pth --out ../diag_e75_crop512 > ../diag_e75_crop512/log_eval.txt 2>&1
echo "crop512 eval done (rerun) $(date '+%F %T')" >> $L/queue19.log
