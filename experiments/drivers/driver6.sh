# stage 6b: rerun the two LPIPS follow-up runs that crashed (RESEARCH_LOG.md section 49 correction)
cd c:/Users/Adriana/Documents/School/CSC490/rtx4900
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
PY=./.venv/Scripts/python.exe
L=../overnight
run() { n=$1; shift; echo "start $n $(date '+%F %T')" >> $L/queue6.log; "$@" > $L/$n.log 2>&1; echo "end $n $(date '+%F %T') exit $?" >> $L/queue6.log; }
FT="$PY -W ignore -u scripts/finetune_amt.py --atd_root ../atd12k_data --amt_dir models/AMT --out runs --bs 8 --lr 2e-5 --workers 4 --size S --steps 15000 --loss lpips"
run AMT-S_lpips_m1_s2 $FT --mult 1 --seed 2 --name AMT-S_lpips_m1_s2 &
run AMT-S_lpips_m2 $FT --mult 2 --seed 0 --name AMT-S_lpips_m2 &
wait
run lpips_eval2 $PY -W ignore -I scripts/diagnostics/external_baselines.py ../atd12k_data --amt_dir models/AMT --models "" \
  --ft AMT-S_base=S:runs/AMT-S_atd/last.pth AMT-S_lpips_m05=S:runs/AMT-S_lpips_m05/last.pth AMT-S_lpips_m1=S:runs/AMT-S_lpips_m1/last.pth \
  AMT-S_lpips_m1_s1=S:runs/AMT-S_lpips_m1_s1/last.pth AMT-S_lpips_m1_s2=S:runs/AMT-S_lpips_m1_s2/last.pth AMT-S_lpips_m2=S:runs/AMT-S_lpips_m2/last.pth \
  AMT-S_lpips_m3=S:runs/AMT-S_lpips_m3/last.pth --out $L/lpips_eval2
echo "ALL DONE 6 $(date '+%F %T')" >> $L/queue6.log
