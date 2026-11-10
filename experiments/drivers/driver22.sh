# section 75 round 7 (RESEARCH_LOG.md): evaluates AMT-L (round 6) when its training ends, then the three stray-penalty arms side by side (3 x 6 GB), then the AMT-G run of round 6. Replaces driver21.sh after AMT-L started. Run from the repository root with Git Bash.
cd c:/Users/Adriana/Documents/School/CSC490/rtx4900
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
PY=./.venv/Scripts/python.exe
L=../overnight
until grep -q "^best val PSNR" $L/AMT-L_crop512.log 2>/dev/null; do sleep 60; done
mkdir -p ../diag_e75_AMT-L_crop512
$PY -W ignore -I scripts/diagnostics/scale_blend.py ../atd12k_data --amt_dir models/AMT --size L --proxy ../overnight/atd_difficulty.csv --ckpts AMT-L_crop512=runs/AMT-L_crop512/last.pth --out ../diag_e75_AMT-L_crop512 > ../diag_e75_AMT-L_crop512/log_eval.txt 2>&1
echo "AMT-L_crop512 eval done $(date '+%F %T')" >> $L/queue22.log
K="-W ignore -u scripts/finetune_amt_gan2.py --atd_root ../atd12k_data --amt_dir models/AMT --size S --out runs --steps 30000 --bs 8 --crop 256 --lr 4e-5 --loss lpips --mult 1 --seed 0 --workers 3"
$PY $K --name AMT-S_lp_stray1 --stray_mult 1 > $L/AMT-S_lp_stray1.log 2>&1 &
$PY $K --name AMT-S_adv_stray1 --adv 0.03 --stray_mult 1 > $L/AMT-S_adv_stray1.log 2>&1 &
$PY $K --name AMT-S_adv_stray3 --adv 0.03 --stray_mult 3 > $L/AMT-S_adv_stray3.log 2>&1 &
wait
H=runs/AMT-S_lpips_m1_lr4e-5_30k/last.pth; G=runs/AMT-S_gan_a003/last.pth
mkdir -p ../diag_e76
$PY -W ignore -I scripts/diagnostics/stray_edges.py ../atd12k_data --amt_dir models/AMT --split val --out ../diag_e76 --models "head=$H,adv003=$G,mix25=interp|$H|$G|0.25,mix50=interp|$H|$G|0.5,mix75=interp|$H|$G|0.75,K1=runs/AMT-S_lp_stray1/last.pth,K2=runs/AMT-S_adv_stray1/last.pth,K3=runs/AMT-S_adv_stray3/last.pth" > ../diag_e76/log_val.txt 2>&1
echo "stray arms val eval done $(date '+%F %T')" >> $L/queue22.log
# AMT-G with 384 crops (round 6)
$PY -W ignore -u scripts/finetune_amt_gan2.py --atd_root ../atd12k_data --amt_dir models/AMT --size G --out runs --steps 30000 --lr 4e-5 --loss lpips --mult 1 --workers 4 --name AMT-G_crop384 --bs 8 --crop 384 --seed 0 > $L/AMT-G_crop384.log 2>&1
if grep -q "^best val PSNR" $L/AMT-G_crop384.log; then
  mkdir -p ../diag_e75_AMT-G_crop384
  $PY -W ignore -I scripts/diagnostics/scale_blend.py ../atd12k_data --amt_dir models/AMT --size G --proxy ../overnight/atd_difficulty.csv --ckpts AMT-G_crop384=runs/AMT-G_crop384/last.pth --out ../diag_e75_AMT-G_crop384 > ../diag_e75_AMT-G_crop384/log_eval.txt 2>&1
  echo "AMT-G_crop384 eval done $(date '+%F %T')" >> $L/queue22.log
else echo "AMT-G_crop384 TRAINING FAILED $(date '+%F %T')" >> $L/queue22.log; fi
echo "ALL DONE 22 $(date '+%F %T')" >> $L/queue22.log
