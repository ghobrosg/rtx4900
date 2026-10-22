#!/usr/bin/env bash
# Run on the rented machine (ssh ... 'bash -s' < toon_run.sh): ToonCrafter zero-shot on the 100 selected ATD-12K test triplets, in the background. Resumable (finished triplets are skipped).
cd ~/csc490/tooncrafter
source ../.venv_toon/bin/activate
nohup python -u toon_baseline.py ../atd12k_data --selection selection.json --out ../toon_out > ~/csc490/logs/toon_run.log 2>&1 &
echo "started toon_run"
