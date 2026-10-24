# stage 8 (RESEARCH_LOG.md section 53): slider on the LPIPS arm, frozen-module ablation, automatic replication of hard-case arms by the pre-registered rule.
# Waits for queue 5 (hard-case arms + evaluation) and queue 6 (LPIPS reruns + evaluation).
cd c:/Users/Adriana/Documents/School/CSC490/rtx4900
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
PY=./.venv/Scripts/python.exe
L=../overnight
until grep -q "ALL DONE 5" $L/queue5.log 2>/dev/null && grep -q "ALL DONE 6" $L/queue6.log 2>/dev/null; do sleep 60; done
run() { n=$1; shift; echo "start $n $(date '+%F %T')" >> $L/queue7.log; "$@" > $L/$n.log 2>&1; echo "end $n $(date '+%F %T') exit $?" >> $L/queue7.log; }
# 1. weight-blend slider between the published AMT-S and the LPIPS-term fine-tune (training-free), test set
run slider_lpips $PY -W ignore -I scripts/diagnostics/wise_amt.py ../atd12k_data --amt_dir models/AMT --ft runs/AMT-S_lpips_m1/last.pth --split test --alphas 0,0.25,0.5,0.75,1 &
# 2. frozen-module ablation (two lanes)
FZ="$PY -W ignore -u scripts/finetune_amt_freeze.py --atd_root ../atd12k_data --amt_dir models/AMT --out runs --bs 8 --lr 2e-5 --workers 5 --size S --steps 15000 --loss lpips --mult 1 --seed 0"
run AMT-S_freeze_motion $FZ --freeze motion --name AMT-S_freeze_motion &
run AMT-S_freeze_rest $FZ --freeze rest --name AMT-S_freeze_rest &
wait
run freeze_eval $PY -W ignore -I scripts/diagnostics/external_baselines.py ../atd12k_data --amt_dir models/AMT --models "" \
  --ft AMT-S_base=S:runs/AMT-S_atd/last.pth AMT-S_lpips_m1=S:runs/AMT-S_lpips_m1/last.pth AMT-S_freeze_motion=S:runs/AMT-S_freeze_motion/last.pth AMT-S_freeze_rest=S:runs/AMT-S_freeze_rest/last.pth --out $L/freeze_eval
# 3. replicate the hard-case arms that satisfy the section-50 claim rule (seeds 1 and 2)
$PY -W ignore -I scripts/diagnostics/hard_decide.py $L/hard_eval/external_per_triplet.csv --ref AMT-S_lpips_m1 --arms AMT-S_hard_over,AMT-S_hard_w,AMT-S_hard_sak 2> $L/hard_decide.txt > $L/hard_qualify.txt
echo "qualifying arms: $(tr '\n' ' ' < $L/hard_qualify.txt)" >> $L/queue7.log
HF="$PY -W ignore -u scripts/finetune_amt_hard.py --atd_root ../atd12k_data --amt_dir models/AMT --out runs --bs 8 --lr 2e-5 --workers 4 --size S --steps 15000 --loss lpips --mult 1 --hard_csv $L/atd_difficulty.csv"
EVALARMS=""
for arm in $(cat $L/hard_qualify.txt); do
  case $arm in
    AMT-S_hard_over) flags="--hard_mode oversample --hard_factor 3";;
    AMT-S_hard_w) flags="--hard_mode weight --hard_factor 3";;
    AMT-S_hard_sak) flags="--sakuga_root ../sakuga_triplets --sakuga_leak ../sakuga_triplets/leak_flagged.csv --sakuga_min_diff 9.3";;
  esac
  for s in 1 2; do run ${arm}_s$s $HF $flags --seed $s --name ${arm}_s$s & EVALARMS="$EVALARMS ${arm}_s$s=S:runs/${arm}_s$s/last.pth"; done
done
wait
if [ -n "$EVALARMS" ]; then
  run hard_seeds_eval $PY -W ignore -I scripts/diagnostics/external_baselines.py ../atd12k_data --amt_dir models/AMT --models "" \
    --ft AMT-S_lpips_m1=S:runs/AMT-S_lpips_m1/last.pth AMT-S_lpips_m1_s1=S:runs/AMT-S_lpips_m1_s1/last.pth AMT-S_lpips_m1_s2=S:runs/AMT-S_lpips_m1_s2/last.pth $EVALARMS --out $L/hard_seeds_eval
fi
echo "ALL DONE 7 $(date '+%F %T')" >> $L/queue7.log
