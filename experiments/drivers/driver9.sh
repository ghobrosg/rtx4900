# stage 10 (RESEARCH_LOG.md section 55): learning-rate / length follow-up and seeds of the frozen-module arms; three lanes on the local GPU
cd c:/Users/Adriana/Documents/School/CSC490/rtx4900
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
PY=./.venv/Scripts/python.exe
L=../overnight
run() { n=$1; shift; echo "start $n $(date '+%F %T')" >> $L/queue9.log; "$@" > $L/$n.log 2>&1; echo "end $n $(date '+%F %T') exit $?" >> $L/queue9.log; }
FT="$PY -W ignore -u scripts/finetune_amt.py --atd_root ../atd12k_data --amt_dir models/AMT --out runs --bs 8 --workers 5 --size S --loss lpips --mult 1 --seed 0"
FZ="$PY -W ignore -u scripts/finetune_amt_freeze.py --atd_root ../atd12k_data --amt_dir models/AMT --out runs --bs 8 --lr 2e-5 --workers 5 --size S --steps 15000 --loss lpips --mult 1"
( run AMT-S_lpips_m1_lr4e-5_30k $FT --lr 4e-5 --steps 30000 --name AMT-S_lpips_m1_lr4e-5_30k; run AMT-S_lpips_m1_lr8e-5 $FT --lr 8e-5 --steps 15000 --name AMT-S_lpips_m1_lr8e-5 ) &
( run AMT-S_freeze_motion_s1 $FZ --freeze motion --seed 1 --name AMT-S_freeze_motion_s1; run AMT-S_freeze_motion_s2 $FZ --freeze motion --seed 2 --name AMT-S_freeze_motion_s2 ) &
( run AMT-S_freeze_rest_s1 $FZ --freeze rest --seed 1 --name AMT-S_freeze_rest_s1; run AMT-S_freeze_rest_s2 $FZ --freeze rest --seed 2 --name AMT-S_freeze_rest_s2 ) &
wait
run followup_eval $PY -W ignore -I scripts/diagnostics/external_baselines.py ../atd12k_data --amt_dir models/AMT --models "" \
  --ft AMT-S_lpips_m1=S:runs/AMT-S_lpips_m1/last.pth AMT-S_lpips_m1_lr1e-5=S:runs/AMT-S_lpips_m1_lr1e-5/last.pth AMT-S_lpips_m1_lr4e-5=S:runs/AMT-S_lpips_m1_lr4e-5/last.pth \
  AMT-S_lpips_m1_30k=S:runs/AMT-S_lpips_m1_30k/last.pth AMT-S_lpips_m1_lr4e-5_30k=S:runs/AMT-S_lpips_m1_lr4e-5_30k/last.pth AMT-S_lpips_m1_lr8e-5=S:runs/AMT-S_lpips_m1_lr8e-5/last.pth \
  AMT-S_freeze_motion=S:runs/AMT-S_freeze_motion/last.pth AMT-S_freeze_motion_s1=S:runs/AMT-S_freeze_motion_s1/last.pth AMT-S_freeze_motion_s2=S:runs/AMT-S_freeze_motion_s2/last.pth \
  AMT-S_freeze_rest=S:runs/AMT-S_freeze_rest/last.pth AMT-S_freeze_rest_s1=S:runs/AMT-S_freeze_rest_s1/last.pth AMT-S_freeze_rest_s2=S:runs/AMT-S_freeze_rest_s2/last.pth --out $L/followup_eval
echo "ALL DONE 9 $(date '+%F %T')" >> $L/queue9.log
