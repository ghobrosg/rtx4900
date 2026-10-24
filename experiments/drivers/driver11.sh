# stage 12 (RESEARCH_LOG.md section 59): constrained input-scale policy for AMT-S, AMT-L, AMT-G (published and fine-tuned)
cd c:/Users/Adriana/Documents/School/CSC490/rtx4900
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
PY=./.venv/Scripts/python.exe
L=../overnight
mkdir -p ../diag_scaleprobe2
P="$PY -W ignore -I scripts/diagnostics/scale_probe2.py ../atd12k_data --amt_dir models/AMT --proxy $L/atd_difficulty.csv --out ../diag_scaleprobe2"
$P --size S --ckpts "published,head=runs/AMT-S_lpips_m1_lr4e-5_30k/last.pth" > ../diag_scaleprobe2/log_S.txt 2>&1 &
$P --size L --ckpts "published,lpips_s0=../remote_results/runs/AMT-L_lpips_s0/last.pth" > ../diag_scaleprobe2/log_L.txt 2>&1 &
$P --size G --ckpts "published,lpips_s0=../remote_results/runs/AMT-G_lpips_s0/last.pth" > ../diag_scaleprobe2/log_G.txt 2>&1 &
wait
echo "ALL DONE 11 $(date '+%F %T')" >> $L/queue11.log
