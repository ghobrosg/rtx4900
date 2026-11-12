# section 86d: ToonCrafter + a2s_clean on 90 Sakuga test triplets, seeds 123 / 7 / 2024 (frozen pipeline replication).
R=c:/Users/Adriana/Documents/School/CSC490
L=$R/overnight
cd $R/external_dl/toon/code
export HF_HUB_OFFLINE=1
PY=$R/external_dl/toon/venv/Scripts/python.exe
S=$R/rtx4900/scripts/diagnostics/toon_sketch.py
A=$R/external_dl/anime2sketch
for SD in 123 7 2024; do
$PY -W ignore -u $S $R/atd12k_data --names $R/diag_e91/names_sakuga.json --repo $R/rtx4900 --split sakuga --sakuga $R/sakuga_triplets --arms a2s_clean --a2s $A --seed $SD --out $R/diag_e91/out > $L/toon86_sakuga_s$SD.log 2>&1
echo "sakuga a2s_clean seed $SD done $(date '+%F %T')" >> $L/queue32.log
done
