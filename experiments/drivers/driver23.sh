# section 75 round 8 (RESEARCH_LOG.md): replaces driver22.sh after the AMT-G run was dropped. Waits for the three stray-penalty arms (started by driver22.sh), evaluates them on validation, then trains and evaluates the external-flow fine-tune with 512 crops. Run from the repository root with Git Bash.
cd c:/Users/Adriana/Documents/School/CSC490/rtx4900
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
PY=./.venv/Scripts/python.exe
L=../overnight
for n in lp_stray1 adv_stray1 adv_stray3; do until grep -q "^best val PSNR" $L/AMT-S_$n.log 2>/dev/null; do sleep 60; done; done
H=runs/AMT-S_lpips_m1_lr4e-5_30k/last.pth; G=runs/AMT-S_gan_a003/last.pth
mkdir -p ../diag_e76
$PY -W ignore -I scripts/diagnostics/stray_edges.py ../atd12k_data --amt_dir models/AMT --split val --out ../diag_e76 --models "head=$H,adv003=$G,mix25=interp|$H|$G|0.25,mix50=interp|$H|$G|0.5,mix75=interp|$H|$G|0.75,K1=runs/AMT-S_lp_stray1/last.pth,K2=runs/AMT-S_adv_stray1/last.pth,K3=runs/AMT-S_adv_stray3/last.pth" > ../diag_e76/log_val.txt 2>&1
echo "stray arms val eval done $(date '+%F %T')" >> $L/queue23.log
$PY -W ignore -u scripts/finetune_amt_flow.py --atd_root ../atd12k_data --amt_dir models/AMT --flows ../diag_e74/flows --val_flows ../diag_e73/flows --name AMT-S_flow_crop512 --out runs --steps 30000 --bs 8 --crop 512 --lr 4e-5 --workers 4 --seed 0 --lam 0.5 --p_inject 0.7 --mult 1.0 > $L/AMT-S_flow_crop512.log 2>&1
if grep -q "^best val PSNR" $L/AMT-S_flow_crop512.log; then
  mkdir -p ../diag_e77
  $PY -W ignore -I scripts/diagnostics/flow_inject_e73.py ../atd12k_data --amt_dir models/AMT --ckpt runs/AMT-S_flow_crop512/best.pth --flows ../diag_e73/flows --out ../diag_e77 --tag e2b_crop512 > ../diag_e77/log_eval.txt 2>&1
  echo "flow_crop512 eval done $(date '+%F %T')" >> $L/queue23.log
else echo "flow_crop512 TRAINING FAILED $(date '+%F %T')" >> $L/queue23.log; fi
echo "ALL DONE 23 $(date '+%F %T')" >> $L/queue23.log
