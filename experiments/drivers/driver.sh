cd 'c:/Users/Adriana/Documents/School/CSC490/rtx4900'
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
PY=./.venv/Scripts/python.exe
L=../overnight
run() { n=$1; shift; echo "start $n $(date '+%F %T')" >> $L/queue.log; "$@" > $L/$n.log 2>&1; echo "end $n $(date '+%F %T') exit $?" >> $L/queue.log; }
ANIM="$PY -W ignore -u scripts/train_animation.py --atd_root ../atd12k_data --out runs --steps 20000 --workers 12"
# stage 1: seeds of the animation-stage headline
run A_atd_s1        $ANIM --model A --init_gen runs/A/best.pth --name A_atd_s1 --seed 1
run B_atd_frozen_s1 $ANIM --model B --init_gen runs/C_control_tskh432/best.pth --name B_atd_frozen_s1 --seed 1
run A_atd_s2        $ANIM --model A --init_gen runs/A/best.pth --name A_atd_s2 --seed 2
run B_atd_frozen_s2 $ANIM --model B --init_gen runs/C_control_tskh432/best.pth --name B_atd_frozen_s2 --seed 2
# stage 2: SEA-RAFT unfreezing arms (one at a time: a tuned SEA-RAFT run needs about 25 GB of GPU memory)
ARM="$PY -W ignore -u scripts/train_flow_finetune.py --dataset atd12k --atd_root ../atd12k_data --init_gen runs/C_control_tskh432/best.pth --out runs --raft_scale 0 --bs 16 --steps 20000 --val_every 2000 --n_val 500 --workers 12 --seed 0"
run B_atd_all     $ARM --name B_atd_all --train_parts all
run B_atd_enc     $ARM --name B_atd_enc --train_parts encoders
run B_atd_heads   $ARM --name B_atd_heads --train_parts heads
# stage 3: one consolidated test pass and the flow error of the tuned SEA-RAFTs on AnimeRun
run final_eval $PY -W ignore -I scripts/diagnostics/atd12k_check.py ../atd12k_data --skip_spring --out $L/final_atd12k \
  --extra_gen A_atd=A_atd/best.pth A_atd_s1=A_atd_s1/best.pth A_atd_s2=A_atd_s2/best.pth B_atd_frozen=B_atd_frozen/best.pth \
  B_atd_frozen_s1=B_atd_frozen_s1/best.pth B_atd_frozen_s2=B_atd_frozen_s2/best.pth B_atd_all=B_atd_all/best.pth B_atd_enc=B_atd_enc/best.pth B_atd_heads=B_atd_heads/best.pth
run anim_flow  $PY -W ignore -I scripts/diagnostics/animerun_check.py flow ../animerun_data/AnimeRun_v2/test --n 300 --runs runs
echo "ALL DONE $(date '+%F %T')" >> $L/queue.log
