# section 92: ToonCrafter with real animators' sketches (Anita), through the hand-sketch path, seeds 123 / 7 / 2024.
# Waits for driver36 (section 91 synthetic arms) so two ToonCrafter jobs never share the GPU.
R=c:/Users/Adriana/Documents/School/CSC490
L=$R/overnight
until grep -q "queue36 finished" $L/queue36.log 2>/dev/null; do sleep 60; done
cd $R/external_dl/toon/code
export HF_HUB_OFFLINE=1
PY=$R/external_dl/toon/venv/Scripts/python.exe
S=$R/rtx4900/scripts/diagnostics/toon_sketch.py
for C in sk_a2s sk_raw gt_a2s; do
for SD in 123 7 2024; do
$PY -W ignore -u $S $R/atd12k_data --names $R/diag_e95/names_anita.json --split sakuga --sakuga $R/diag_e95 --ext png --repo $R/rtx4900 --arms hand --hand_dir $R/diag_e95/sketches/$C --seed $SD --out $R/diag_e95/out_$C > $L/toon92_${C}_s$SD.log 2>&1
echo "92 $C seed $SD done $(date '+%F %T')" >> $L/queue37.log
done
done
echo "queue37 finished $(date '+%F %T')" >> $L/queue37.log
