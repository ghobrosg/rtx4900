# sections 87-89: ToonCrafter + a2s_clean on fresh Sakuga set 2 (seeds 123/7/2024), the demo clip (seeds 123/7/2024), extra seeds on ATD test set 1.
R=c:/Users/Adriana/Documents/School/CSC490
L=$R/overnight
cd $R/external_dl/toon/code
export HF_HUB_OFFLINE=1
PY=$R/external_dl/toon/venv/Scripts/python.exe
S=$R/rtx4900/scripts/diagnostics/toon_sketch.py
A=$R/external_dl/anime2sketch
for SD in 123 7 2024; do
$PY -W ignore -u $S $R/atd12k_data --names $R/diag_e91/names_sakuga2.json --repo $R/rtx4900 --split sakuga --sakuga $R/sakuga_triplets --arms a2s_clean --a2s $A --seed $SD --out $R/diag_e91/out2 > $L/toon87_sakuga2_s$SD.log 2>&1
echo "sakuga2 seed $SD done $(date '+%F %T')" >> $L/queue33.log
done
for SD in 123 7 2024; do
$PY -W ignore -u $S $R/atd12k_data --names $R/diag_e92/clip/names.json --repo $R/rtx4900 --split sakuga --sakuga $R/diag_e92/clip --ext png --arms a2s_clean --a2s $A --seed $SD --out $R/diag_e92/out > $L/toon89_clip_s$SD.log 2>&1
echo "clip seed $SD done $(date '+%F %T')" >> $L/queue33.log
done
for SD in 11 42 99 314 2718; do
$PY -W ignore -u $S $R/atd12k_data --names $R/diag_e87/names.json --repo $R/rtx4900 --arms a2s_clean --a2s $A --seed $SD --out $R/diag_e87/out > $L/toon88_test_s$SD.log 2>&1
echo "test1 seed $SD done $(date '+%F %T')" >> $L/queue33.log
done
