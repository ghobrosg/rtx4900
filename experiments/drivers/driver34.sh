# section 90: ToonCrafter with the hand-drawn sketches (seeds 123 / 7 / 2024), then resume driver33 (toon_sketch.py skips finished outputs).
R=c:/Users/Adriana/Documents/School/CSC490
L=$R/overnight
cd $R/external_dl/toon/code
export HF_HUB_OFFLINE=1
PY=$R/external_dl/toon/venv/Scripts/python.exe
S=$R/rtx4900/scripts/diagnostics/toon_sketch.py
for SD in 123 7 2024; do
$PY -W ignore -u $S $R/atd12k_data --names $R/diag_e93/names_hand.json --repo $R/rtx4900 --arms hand --hand_dir $R/human_sketch/drawn --seed $SD --out $R/diag_e93/out > $L/toon90_hand_s$SD.log 2>&1
echo "hand seed $SD done $(date '+%F %T')" >> $L/queue34.log
done
bash $R/rtx4900/experiments/drivers/driver33.sh
# section 90b (appended while running; executes after driver33): style conversions of the hand drawings
for SD in 123 7 2024; do
$PY -W ignore -u $S $R/atd12k_data --names $R/diag_e93/names_hand.json --repo $R/rtx4900 --arms hand_thin,hand_a2s --hand_dir $R/human_sketch/drawn --a2s $R/external_dl/anime2sketch --seed $SD --out $R/diag_e93/out > $L/toon90b_hand_s$SD.log 2>&1
echo "hand conversions seed $SD done $(date '+%F %T')" >> $L/queue34.log
done
