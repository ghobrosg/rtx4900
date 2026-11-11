# section 75 round 9 (RESEARCH_LOG.md): seeds 1 and 2 of the external-flow fine-tune with 512 crops, one training job at a time (17.7 GB). Run from the repository root with Git Bash.
cd c:/Users/Adriana/Documents/School/CSC490/rtx4900
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
PY=./.venv/Scripts/python.exe
L=../overnight
for S in 1 2; do
  $PY -W ignore -u scripts/finetune_amt_flow.py --atd_root ../atd12k_data --amt_dir models/AMT --flows ../diag_e74/flows --val_flows ../diag_e73/flows --name AMT-S_flow_crop512_s$S --out runs --steps 30000 --bs 8 --crop 512 --lr 4e-5 --workers 4 --seed $S --lam 0.5 --p_inject 0.7 --mult 1.0 > $L/AMT-S_flow_crop512_s$S.log 2>&1
  if grep -q "^best val PSNR" $L/AMT-S_flow_crop512_s$S.log; then
    mkdir -p ../diag_e77_s$S
    $PY -W ignore -I scripts/diagnostics/flow_inject_e73.py ../atd12k_data --amt_dir models/AMT --ckpt runs/AMT-S_flow_crop512_s$S/best.pth --flows ../diag_e73/flows --out ../diag_e77_s$S --tag e2b_crop512_s$S > ../diag_e77_s$S/log_eval.txt 2>&1
    echo "flow_crop512_s$S eval done $(date '+%F %T')" >> $L/queue24.log
  else echo "flow_crop512_s$S TRAINING FAILED $(date '+%F %T')" >> $L/queue24.log; fi
done
echo "ALL DONE 24 $(date '+%F %T')" >> $L/queue24.log
