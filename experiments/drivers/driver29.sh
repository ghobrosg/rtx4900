# section 84b (RESEARCH_LOG.md): ToonCrafter + rough sketch on 92 validation triplets, after the section 83 run has finished. Separate ToonCrafter venv, run from the checkout.
R=c:/Users/Adriana/Documents/School/CSC490
L=$R/overnight
until grep -q "toon full done" $L/queue28.log 2>/dev/null; do sleep 60; done
cd $R/external_dl/toon/code
export HF_HUB_OFFLINE=1
$R/external_dl/toon/venv/Scripts/python.exe -W ignore -u $R/rtx4900/scripts/diagnostics/toon_sketch.py $R/atd12k_data --names $R/diag_e87/names_val.json --repo $R/rtx4900 --split val --arms rough --out $R/diag_e87/out_val > $L/toon_val.log 2>&1
echo "toon val done $(date '+%F %T')" >> $L/queue29.log
