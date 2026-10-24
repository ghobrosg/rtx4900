# stage 4: waits for the first queue (ALL DONE), then fine-tunes pretrained AMT on ATD-12K (RESEARCH_LOG.md section 30)
cd 'c:/Users/Adriana/Documents/School/CSC490/rtx4900'
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
PY=./.venv/Scripts/python.exe
L=../overnight
run() { n=$1; shift; echo "start $n $(date '+%F %T')" >> $L/queue2.log; "$@" > $L/$n.log 2>&1; echo "end $n $(date '+%F %T') exit $?" >> $L/queue2.log; }
until grep -q "ALL DONE" $L/queue.log 2>/dev/null; do sleep 120; done
FT="$PY -W ignore -u scripts/finetune_amt.py --atd_root ../atd12k_data --amt_dir ../external/AMT --out runs --bs 8 --lr 2e-5 --workers 8"
run AMT-S_atd $FT --size S --name AMT-S_atd --steps 15000
run AMT-L_atd $FT --size L --name AMT-L_atd --steps 8000
run amt_final $PY -W ignore -I scripts/diagnostics/external_baselines.py ../atd12k_data --amt_dir ../external/AMT --models S,L \
  --ft AMT-S_atd=S:runs/AMT-S_atd/best.pth AMT-L_atd=L:runs/AMT-L_atd/best.pth --ours $L/final_atd12k/atd12k_per_triplet.csv --out $L/amt_final
echo "ALL DONE 2 $(date '+%F %T')" >> $L/queue2.log
