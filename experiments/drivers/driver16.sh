# section 75 round 3 (RESEARCH_LOG.md): four AMT-S fine-tunes run side by side on one RTX 5090. Run from the repository root with Git Bash.
cd c:/Users/Adriana/Documents/School/CSC490/rtx4900
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
PY=./.venv/Scripts/python.exe
L=../overnight
HEAD=runs/AMT-S_lpips_m1_lr4e-5_30k/last.pth
# R1, R2: replicate E2b (external SEA-RAFT flow in the loop) with seeds 1 and 2
for S in 1 2; do
  $PY -W ignore -u scripts/finetune_amt_flow.py --atd_root ../atd12k_data --amt_dir models/AMT --flows ../diag_e74/flows --val_flows ../diag_e73/flows --name AMT-S_flow_s$S --out runs --steps 30000 --bs 8 --crop 256 --lr 4e-5 --workers 3 --seed $S --lam 0.5 --p_inject 0.7 --mult 1.0 > $L/AMT-S_flow_s$S.log 2>&1 &
done
# R3: headline recipe with 384 px crops (one change: crop)
$PY -W ignore -u scripts/finetune_amt_gan2.py --atd_root ../atd12k_data --amt_dir models/AMT --size S --name AMT-S_crop384 --out runs --steps 30000 --bs 8 --crop 384 --lr 4e-5 --loss lpips --mult 1 --seed 0 --workers 3 > $L/AMT-S_crop384.log 2>&1 &
# R4: short adversarial fine-tune that starts from the headline checkpoint
$PY -W ignore -u scripts/finetune_amt_gan2.py --atd_root ../atd12k_data --amt_dir models/AMT --size S --name AMT-S_gan_warm --out runs --steps 8000 --bs 8 --crop 256 --lr 2e-5 --loss lpips --mult 1 --adv 0.03 --seed 0 --workers 3 --init $HEAD > $L/AMT-S_gan_warm.log 2>&1 &
wait
echo "ALL DONE 16 $(date '+%F %T')" >> $L/queue16.log
