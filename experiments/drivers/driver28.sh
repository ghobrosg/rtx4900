# section 83 (RESEARCH_LOG.md): ToonCrafter + sketch guidance. Waits for the sketch-reading AMT evaluation (driver27) to free the GPU (ToonCrafter needs about
# 24-27 GB), runs a one-triplet smoke test (falling Alice), then the full 92-triplet run. Runs in the separate ToonCrafter venv from the ToonCrafter checkout.
R=c:/Users/Adriana/Documents/School/CSC490
L=$R/overnight
until grep -qE "sketch2 eval done|FAILED" $L/queue27.log 2>/dev/null; do sleep 60; done
cd $R/external_dl/toon/code
PY=$R/external_dl/toon/venv/Scripts/python.exe
export HF_HUB_OFFLINE=1
$PY -W ignore -u $R/rtx4900/scripts/diagnostics/toon_sketch.py $R/atd12k_data --names $R/diag_e87/names_smoke.json --repo $R/rtx4900 --a2s $R/external_dl/anime2sketch --out $R/diag_e87/smoke > $L/toon_smoke.log 2>&1
if [ -f $R/diag_e87/smoke/Disney_v4_20_044383_s2/a2s_rough.png ]; then
  echo "smoke ok $(date '+%F %T')" >> $L/queue28.log
  $PY -W ignore -u $R/rtx4900/scripts/diagnostics/toon_sketch.py $R/atd12k_data --names $R/diag_e87/names.json --repo $R/rtx4900 --a2s $R/external_dl/anime2sketch --out $R/diag_e87/out > $L/toon_full.log 2>&1
  echo "toon full done $(date '+%F %T')" >> $L/queue28.log
else echo "toon SMOKE FAILED $(date '+%F %T')" >> $L/queue28.log; fi
