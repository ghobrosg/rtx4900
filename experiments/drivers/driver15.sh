# stage 16 (RESEARCH_LOG.md section 64): scale-augmentation arm on AMT-S; waits for queue 14 (section 63 arms), then evaluates soup + section 63 arms + scaleaug
cd c:/Users/Adriana/Documents/School/CSC490/rtx4900
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
PY=./.venv/Scripts/python.exe
L=../overnight
until grep -q "ALL DONE 14" $L/queue14.log 2>/dev/null; do sleep 60; done
echo "start AMT-S_scaleaug $(date '+%F %T')" >> $L/queue15.log
$PY -W ignore -u scripts/finetune_amt_scale.py --atd_root ../atd12k_data --amt_dir models/AMT --out runs --bs 8 --workers 4 --size S --loss lpips --mult 1 --lr 4e-5 --steps 30000 --seed 0 --scale_aug 0.5 --name AMT-S_scaleaug > $L/AMT-S_scaleaug.log 2>&1 &
mkdir -p ../diag_eval4
E="$PY -W ignore -I scripts/diagnostics/eval_models.py --amt_dir models/AMT --data ../atd12k_data --sakuga ../sakuga_triplets --out ../diag_eval4 --size S"
M="published,head_s0=runs/AMT-S_lpips_m1_lr4e-5_30k/last.pth,soup=runs/AMT-S_soup/last.pth,dists=runs/AMT-S_dists/last.pth,lpips_edge=runs/AMT-S_lpips_edge/last.pth,gan_a010=runs/AMT-S_gan_a010/last.pth,gan_a003=runs/AMT-S_gan_a003/last.pth"
$E --dataset atd --models "$M" > ../diag_eval4/log_atd_S.txt 2>&1
$E --dataset sakuga --models "$M" > ../diag_eval4/log_sakuga_S.txt 2>&1
echo "evals done $(date '+%F %T')" >> $L/queue15.log
wait
echo "ALL DONE 15 $(date '+%F %T')" >> $L/queue15.log
