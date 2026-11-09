# section 75 round 3 evaluation: waits for each training run of driver16.sh, then evaluates it (test set, level and hard-slice splits). Run from the repository root with Git Bash.
cd c:/Users/Adriana/Documents/School/CSC490/rtx4900
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
PY=./.venv/Scripts/python.exe
L=../overnight
# E2b seeds 1 and 2: same protocol as seed 0 (best.pth by validation PSNR at lam 0.5; lam chosen on 500 validation triplets; injection pass on the 2,000 test triplets)
for S in 1 2; do
  until grep -q "^best val PSNR" $L/AMT-S_flow_s$S.log 2>/dev/null; do sleep 60; done
  mkdir -p ../diag_e75_flow_s$S
  $PY -W ignore -I scripts/diagnostics/flow_inject_e73.py ../atd12k_data --amt_dir models/AMT --ckpt runs/AMT-S_flow_s$S/best.pth --flows ../diag_e73/flows --out ../diag_e75_flow_s$S --tag e2b_s$S > ../diag_e75_flow_s$S/log_eval.txt 2>&1
  echo "flow_s$S eval done $(date '+%F %T')" >> $L/queue17.log
done
# crop 384: scale 1, half-size and the motion-map blend (parameters chosen on validation), same protocol as the headline
until grep -q "^best val PSNR" $L/AMT-S_crop384.log 2>/dev/null; do sleep 60; done
mkdir -p ../diag_e75_crop384
$PY -W ignore -I scripts/diagnostics/scale_blend.py ../atd12k_data --amt_dir models/AMT --ckpts crop384=runs/AMT-S_crop384/last.pth --proxy ../overnight/atd_difficulty.csv --out ../diag_e75_crop384 > ../diag_e75_crop384/log_eval.txt 2>&1
echo "ALL DONE 17 $(date '+%F %T')" >> $L/queue17.log
