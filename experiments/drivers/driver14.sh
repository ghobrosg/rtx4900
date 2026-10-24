# stage 15 (RESEARCH_LOG.md section 63): DISTS-loss, LPIPS+edge and adversarial weight 0.1 arms on AMT-S; waits for the section 62 arms (queue 13)
cd c:/Users/Adriana/Documents/School/CSC490/rtx4900
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
PY=./.venv/Scripts/python.exe
L=../overnight
until grep -q "ALL DONE 13" $L/queue13.log 2>/dev/null; do sleep 60; done
ft() { n=$1; shift; echo "start $n $(date '+%F %T')" >> $L/queue14.log
       $PY -W ignore -u scripts/finetune_amt_gan2.py --atd_root ../atd12k_data --amt_dir models/AMT --out runs --bs 8 --workers 4 --size S --mult 1 --lr 4e-5 --steps 30000 --seed 0 --name $n "$@" > $L/$n.log 2>&1
       echo "end $n $(date '+%F %T') exit $?" >> $L/queue14.log; }
ft AMT-S_dists --loss dists &
ft AMT-S_lpips_edge --loss lpips_edge &
ft AMT-S_gan_a010 --loss lpips --adv 0.1 &
wait
echo "ALL DONE 14 $(date '+%F %T')" >> $L/queue14.log
