# stage 9 (RESEARCH_LOG.md section 54): robustness of the LPIPS recipe to learning rate and training length; waits for queue 7
cd c:/Users/Adriana/Documents/School/CSC490/rtx4900
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
PY=./.venv/Scripts/python.exe
L=../overnight
until grep -q "ALL DONE 7" $L/queue7.log 2>/dev/null; do sleep 60; done
run() { n=$1; shift; echo "start $n $(date '+%F %T')" >> $L/queue8.log; "$@" > $L/$n.log 2>&1; echo "end $n $(date '+%F %T') exit $?" >> $L/queue8.log; }
FT="$PY -W ignore -u scripts/finetune_amt.py --atd_root ../atd12k_data --amt_dir models/AMT --out runs --bs 8 --workers 5 --size S --loss lpips --mult 1 --seed 0"
run AMT-S_lpips_m1_lr1e-5 $FT --lr 1e-5 --steps 15000 --name AMT-S_lpips_m1_lr1e-5 &
run AMT-S_lpips_m1_lr4e-5 $FT --lr 4e-5 --steps 15000 --name AMT-S_lpips_m1_lr4e-5 &
run AMT-S_lpips_m1_30k $FT --lr 2e-5 --steps 30000 --name AMT-S_lpips_m1_30k &
wait
run robust_eval $PY -W ignore -I scripts/diagnostics/external_baselines.py ../atd12k_data --amt_dir models/AMT --models "" \
  --ft AMT-S_base=S:runs/AMT-S_atd/last.pth AMT-S_lpips_m1=S:runs/AMT-S_lpips_m1/last.pth AMT-S_lpips_m1_lr1e-5=S:runs/AMT-S_lpips_m1_lr1e-5/last.pth \
  AMT-S_lpips_m1_lr4e-5=S:runs/AMT-S_lpips_m1_lr4e-5/last.pth AMT-S_lpips_m1_30k=S:runs/AMT-S_lpips_m1_30k/last.pth --out $L/robust_eval
echo "ALL DONE 8 $(date '+%F %T')" >> $L/queue8.log
