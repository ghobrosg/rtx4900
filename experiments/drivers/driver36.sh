# section 91: ToonCrafter with translated / control sketches, through the hand-sketch path (arm "hand", files NAME_trace.png), seeds 123 / 7 / 2024.
# Real drawings first (the pre-registered main test), then the synthetic secondary test on the 45 hard triplets of test set 2.
R=c:/Users/Adriana/Documents/School/CSC490
L=$R/overnight
cd $R/external_dl/toon/code
export HF_HUB_OFFLINE=1
PY=$R/external_dl/toon/venv/Scripts/python.exe
S=$R/rtx4900/scripts/diagnostics/toon_sketch.py
for C in tr tr0 amt_a2s a2s_crop; do
for SD in 123 7 2024; do
$PY -W ignore -u $S $R/atd12k_data --names $R/diag_e94/names_drawn.json --repo $R/rtx4900 --arms hand --hand_dir $R/diag_e94/sketches/$C --seed $SD --out $R/diag_e94/out_$C > $L/toon91_${C}_s$SD.log 2>&1
echo "91 real $C seed $SD done $(date '+%F %T')" >> $L/queue36.log
done
done
for C in syn_tr syn_raw; do
for SD in 123 7 2024; do
$PY -W ignore -u $S $R/atd12k_data --names $R/diag_e94/names_test2_hard.json --repo $R/rtx4900 --arms hand --hand_dir $R/diag_e94/sketches_syn/$C --seed $SD --out $R/diag_e94/out_$C > $L/toon91_${C}_s$SD.log 2>&1
echo "91 synthetic $C seed $SD done $(date '+%F %T')" >> $L/queue36.log
done
done
echo "queue36 finished $(date '+%F %T')" >> $L/queue36.log
