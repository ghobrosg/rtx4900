# section 85 (RESEARCH_LOG.md): ToonCrafter generations for uncertainty-guided compositing. Separate ToonCrafter venv, run from the checkout.
# 1) a2s_clean on validation (for tuning the C1 threshold), 2) a2s_rough2 on test (realistic rough sketch), 3) a2s_rough2 on validation (C2 threshold).
R=c:/Users/Adriana/Documents/School/CSC490
L=$R/overnight
cd $R/external_dl/toon/code
export HF_HUB_OFFLINE=1
PY=$R/external_dl/toon/venv/Scripts/python.exe
S=$R/rtx4900/scripts/diagnostics/toon_sketch.py
A=$R/external_dl/anime2sketch
$PY -W ignore -u $S $R/atd12k_data --names $R/diag_e87/names_val.json --repo $R/rtx4900 --split val --arms a2s_clean --a2s $A --out $R/diag_e87/out_val > $L/toon85_val_clean.log 2>&1
echo "val a2s_clean done $(date '+%F %T')" >> $L/queue30.log
$PY -W ignore -u $S $R/atd12k_data --names $R/diag_e87/names.json --repo $R/rtx4900 --arms a2s_rough2 --a2s $A --out $R/diag_e87/out > $L/toon85_test_rough2.log 2>&1
echo "test a2s_rough2 done $(date '+%F %T')" >> $L/queue30.log
$PY -W ignore -u $S $R/atd12k_data --names $R/diag_e87/names_val.json --repo $R/rtx4900 --split val --arms a2s_rough2 --a2s $A --out $R/diag_e87/out_val > $L/toon85_val_rough2.log 2>&1
echo "val a2s_rough2 done $(date '+%F %T')" >> $L/queue30.log
# section 85d: extra ToonCrafter samples (seeds 7, 2024) of a2s_clean on test and validation
for SD in 7 2024; do
$PY -W ignore -u $S $R/atd12k_data --names $R/diag_e87/names.json --repo $R/rtx4900 --arms a2s_clean --a2s $A --seed $SD --out $R/diag_e87/out > $L/toon85_test_s$SD.log 2>&1
echo "test a2s_clean seed $SD done $(date '+%F %T')" >> $L/queue30.log
$PY -W ignore -u $S $R/atd12k_data --names $R/diag_e87/names_val.json --repo $R/rtx4900 --split val --arms a2s_clean --a2s $A --seed $SD --out $R/diag_e87/out_val > $L/toon85_val_s$SD.log 2>&1
echo "val a2s_clean seed $SD done $(date '+%F %T')" >> $L/queue30.log
done
# section 85 amendment: C3 partial sketch on test set 1 (gated C1 masks); section 85f: frozen pipeline on fresh test set 2
$PY -W ignore -u $S $R/atd12k_data --names $R/diag_e87/names.json --repo $R/rtx4900 --arms a2s_part --a2s $A --masks $R/diag_e88/masks_C1gate.npz --out $R/diag_e87/out > $L/toon85_test_part.log 2>&1
echo "test a2s_part done $(date '+%F %T')" >> $L/queue30.log
$PY -W ignore -u $S $R/atd12k_data --names $R/diag_e89/names_test2.json --repo $R/rtx4900 --arms a2s_clean --a2s $A --out $R/diag_e89/out > $L/toon85_test2.log 2>&1
echo "test2 a2s_clean done $(date '+%F %T')" >> $L/queue30.log
# section 85h: style adapter (our-style rough sketch restyled by Anime2Sketch), test set 1
$PY -W ignore -u $S $R/atd12k_data --names $R/diag_e87/names.json --repo $R/rtx4900 --arms rough_a2s --a2s $A --out $R/diag_e87/out > $L/toon85_test_adapter.log 2>&1
echo "test rough_a2s done $(date '+%F %T')" >> $L/queue30.log
