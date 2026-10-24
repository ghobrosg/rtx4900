# stage 5: loss study on AMT-S (RESEARCH_LOG.md section 43)
cd 'c:/Users/Adriana/Documents/School/CSC490/rtx4900'
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
PY=./.venv/Scripts/python.exe
L=../overnight
run() { n=$1; shift; echo "start $n $(date '+%F %T')" >> $L/queue3.log; "$@" > $L/$n.log 2>&1; echo "end $n $(date '+%F %T') exit $?" >> $L/queue3.log; }
FT="$PY -W ignore -u scripts/finetune_amt.py --atd_root ../atd12k_data --amt_dir ../external/AMT --out runs --bs 8 --lr 2e-5 --workers 8 --size S --steps 15000"
for loss in edge lpips line; do
  for m in 1 3; do
    run AMT-S_${loss}_m${m} $FT --loss $loss --mult $m --name AMT-S_${loss}_m${m}
  done
done
run loss_eval $PY -W ignore -I scripts/diagnostics/external_baselines.py ../atd12k_data --amt_dir ../external/AMT --models "" \
  --ft AMT-S_base=S:runs/AMT-S_atd/last.pth AMT-S_edge_m1=S:runs/AMT-S_edge_m1/last.pth AMT-S_edge_m3=S:runs/AMT-S_edge_m3/last.pth \
  AMT-S_lpips_m1=S:runs/AMT-S_lpips_m1/last.pth AMT-S_lpips_m3=S:runs/AMT-S_lpips_m3/last.pth AMT-S_line_m1=S:runs/AMT-S_line_m1/last.pth AMT-S_line_m3=S:runs/AMT-S_line_m3/last.pth \
  --out $L/loss_eval
echo "ALL DONE 3 $(date '+%F %T')" >> $L/queue3.log
