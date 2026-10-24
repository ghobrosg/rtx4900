# stage 7: hard-case arms (RESEARCH_LOG.md section 50); waits for queue 4 (the LPIPS follow-up) to finish
cd c:/Users/Adriana/Documents/School/CSC490/rtx4900
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
PY=./.venv/Scripts/python.exe
L=../overnight
until grep -q "ALL DONE 4" $L/queue4.log 2>/dev/null; do sleep 60; done
run() { n=$1; shift; echo "start $n $(date '+%F %T')" >> $L/queue5.log; "$@" > $L/$n.log 2>&1; echo "end $n $(date '+%F %T') exit $?" >> $L/queue5.log; }
FT="$PY -W ignore -u scripts/finetune_amt_hard.py --atd_root ../atd12k_data --amt_dir models/AMT --out runs --bs 8 --lr 2e-5 --workers 5 --size S --steps 15000 --loss lpips --mult 1 --seed 0 --hard_csv $L/atd_difficulty.csv"
run AMT-S_hard_over $FT --hard_mode oversample --hard_factor 3 --name AMT-S_hard_over &
run AMT-S_hard_w $FT --hard_mode weight --hard_factor 3 --name AMT-S_hard_w &
run AMT-S_hard_sak $FT --sakuga_root ../sakuga_triplets --sakuga_leak ../sakuga_triplets/leak_flagged.csv --sakuga_min_diff 9.3 --name AMT-S_hard_sak &
wait
run hard_eval $PY -W ignore -I scripts/diagnostics/external_baselines.py ../atd12k_data --amt_dir models/AMT --models "" \
  --ft AMT-S_lpips_m1=S:runs/AMT-S_lpips_m1/last.pth AMT-S_hard_over=S:runs/AMT-S_hard_over/last.pth AMT-S_hard_w=S:runs/AMT-S_hard_w/last.pth AMT-S_hard_sak=S:runs/AMT-S_hard_sak/last.pth --out $L/hard_eval
echo "ALL DONE 5 $(date '+%F %T')" >> $L/queue5.log
