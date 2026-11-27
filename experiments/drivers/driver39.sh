# section 93b: AMT-anchored ToonCrafter (toon_anchor.py, Rahul's change A) on test set 2, float32, arms anc_s1 / anc_blend, seeds 123 / 7 / 2024.
# Equivalence check passed first (free arm = toon_sketch.py a2s_clean outputs, diag_e96/eqcheck), so the existing diag_e89/out outputs are the control.
R=c:/Users/Adriana/Documents/School/CSC490
L=$R/overnight
cd $R/external_dl/toon/code
export HF_HUB_OFFLINE=1
PY=$R/external_dl/toon/venv/Scripts/python.exe
for SD in 123 7 2024; do
$PY -W ignore -u $R/rtx4900/scripts/diagnostics/toon_anchor.py $R/atd12k_data --split test --names $R/rtx4900/results/final/85_confirmation_test2/names_test2.json --cache_dir $R/diag_e96/halfscale --cache_prefix cache_test2_ --repo $R/rtx4900 --a2s $R/external_dl/anime2sketch --arms anc_s1,anc_blend --seed $SD --out $R/diag_e96/out_anchor > $L/toon93b_s$SD.log 2>&1
echo "93b seed $SD done $(date '+%F %T')" >> $L/queue39.log
done
echo "queue39 finished $(date '+%F %T')" >> $L/queue39.log
