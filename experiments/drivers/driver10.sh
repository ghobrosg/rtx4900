# stage 11 (RESEARCH_LOG.md section 56): seeds 1 and 2 of the validation-selected headline setting (lr 4e-5, 30,000 steps, LPIPS x1)
cd c:/Users/Adriana/Documents/School/CSC490/rtx4900
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
PY=./.venv/Scripts/python.exe
L=../overnight
run() { n=$1; shift; echo "start $n $(date '+%F %T')" >> $L/queue10.log; "$@" > $L/$n.log 2>&1; echo "end $n $(date '+%F %T') exit $?" >> $L/queue10.log; }
FT="$PY -W ignore -u scripts/finetune_amt.py --atd_root ../atd12k_data --amt_dir models/AMT --out runs --bs 8 --workers 6 --size S --loss lpips --mult 1 --lr 4e-5 --steps 30000"
run AMT-S_head_s1 $FT --seed 1 --name AMT-S_head_s1 &
run AMT-S_head_s2 $FT --seed 2 --name AMT-S_head_s2 &
wait
run head_eval $PY -W ignore -I scripts/diagnostics/external_baselines.py ../atd12k_data --amt_dir models/AMT --models "" \
  --ft AMT-S_base=S:runs/AMT-S_atd/last.pth AMT-S_lpips_m1=S:runs/AMT-S_lpips_m1/last.pth AMT-S_head_s0=S:runs/AMT-S_lpips_m1_lr4e-5_30k/last.pth \
  AMT-S_head_s1=S:runs/AMT-S_head_s1/last.pth AMT-S_head_s2=S:runs/AMT-S_head_s2/last.pth --out $L/head_eval
echo "ALL DONE 10 $(date '+%F %T')" >> $L/queue10.log
