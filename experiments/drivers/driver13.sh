# stage 14 (RESEARCH_LOG.md section 62): adversarial arms run locally now (moved from the rented machine); same recipe as deploy/run_day4.sh
cd c:/Users/Adriana/Documents/School/CSC490/rtx4900
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
PY=./.venv/Scripts/python.exe
L=../overnight
ft() { n=$1; shift; echo "start $n $(date '+%F %T')" >> $L/queue13.log
       $PY -W ignore -u scripts/finetune_amt_gan.py --atd_root ../atd12k_data --amt_dir models/AMT --out runs --bs 8 --workers 4 --size S --loss lpips --mult 1 --lr 4e-5 --steps 30000 --seed 0 --name $n "$@" > $L/$n.log 2>&1
       echo "end $n $(date '+%F %T') exit $?" >> $L/queue13.log; }
ft AMT-S_gan_a001 --adv 0.01 &
ft AMT-S_gan_a003 --adv 0.03 &
wait
echo "ALL DONE 13 $(date '+%F %T')" >> $L/queue13.log
