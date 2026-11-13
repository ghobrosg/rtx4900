# section 88b: extra ToonCrafter samples (seeds 11, 42, 99, 314, 2718) of a2s_clean on test set 2 (diag_e89) for the samples curve.
R=c:/Users/Adriana/Documents/School/CSC490
L=$R/overnight
cd $R/external_dl/toon/code
export HF_HUB_OFFLINE=1
PY=$R/external_dl/toon/venv/Scripts/python.exe
S=$R/rtx4900/scripts/diagnostics/toon_sketch.py
A=$R/external_dl/anime2sketch
for SD in 11 42 99 314 2718; do
$PY -W ignore -u $S $R/atd12k_data --names $R/diag_e89/names_test2.json --repo $R/rtx4900 --arms a2s_clean --a2s $A --seed $SD --out $R/diag_e89/out > $L/toon88b_test2_s$SD.log 2>&1
echo "test2 a2s_clean seed $SD done $(date '+%F %T')" >> $L/queue35.log
done
