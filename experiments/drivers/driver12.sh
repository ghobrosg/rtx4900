# stage 13 (RESEARCH_LOG.md section 60): DISTS and the second dataset (Sakuga test triplets) for AMT-S, AMT-L, AMT-G; waits for queue 11 (scale probes) to avoid overloading the GPU
cd c:/Users/Adriana/Documents/School/CSC490/rtx4900
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
PY=./.venv/Scripts/python.exe
L=../overnight
until grep -q "ALL DONE 11" $L/queue11.log 2>/dev/null; do sleep 60; done
mkdir -p ../diag_eval2
E="$PY -W ignore -I scripts/diagnostics/eval_models.py --amt_dir models/AMT --data ../atd12k_data --sakuga ../sakuga_triplets --out ../diag_eval2"
RR=../remote_results/runs
MS="published,plain=runs/AMT-S_atd/last.pth,lpips_m1=runs/AMT-S_lpips_m1/last.pth,head_s0=runs/AMT-S_lpips_m1_lr4e-5_30k/last.pth,head_s1=runs/AMT-S_head_s1/last.pth,head_s2=runs/AMT-S_head_s2/last.pth"
ML="published,plain=$RR/AMT-L_base_s0/last.pth,lpips_s0=$RR/AMT-L_lpips_s0/last.pth,lpips_s1=$RR/AMT-L_lpips_s1/last.pth"
MG="published,plain=$RR/AMT-G_base_s0/last.pth,lpips_s0=$RR/AMT-G_lpips_s0/last.pth,lpips_s1=$RR/AMT-G_lpips_s1/last.pth"
$E --dataset atd --size S --models "$MS" > ../diag_eval2/log_atd_S.txt 2>&1 &
$E --dataset atd --size L --models "$ML" > ../diag_eval2/log_atd_L.txt 2>&1 &
$E --dataset atd --size G --models "$MG" > ../diag_eval2/log_atd_G.txt 2>&1 &
wait
$E --dataset sakuga --size S --models "$MS" > ../diag_eval2/log_sakuga_S.txt 2>&1 &
$E --dataset sakuga --size L --models "$ML" > ../diag_eval2/log_sakuga_L.txt 2>&1 &
$E --dataset sakuga --size G --models "$MG" > ../diag_eval2/log_sakuga_G.txt 2>&1 &
wait
echo "ALL DONE 12 $(date '+%F %T')" >> $L/queue12.log
