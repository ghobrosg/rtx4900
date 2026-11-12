# section 85g adopted: extra ToonCrafter samples (seeds 7, 2024) of a2s_clean on fresh test set 2 (diag_e89) for the frozen median-of-3 pipeline.
R=c:/Users/Adriana/Documents/School/CSC490
L=$R/overnight
cd $R/external_dl/toon/code
export HF_HUB_OFFLINE=1
PY=$R/external_dl/toon/venv/Scripts/python.exe
S=$R/rtx4900/scripts/diagnostics/toon_sketch.py
A=$R/external_dl/anime2sketch
for SD in 7 2024; do
$PY -W ignore -u $S $R/atd12k_data --names $R/diag_e89/names_test2.json --repo $R/rtx4900 --arms a2s_clean --a2s $A --seed $SD --out $R/diag_e89/out > $L/toon85_test2_s$SD.log 2>&1
echo "test2 a2s_clean seed $SD done $(date '+%F %T')" >> $L/queue31.log
done
