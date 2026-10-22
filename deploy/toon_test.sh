#!/usr/bin/env bash
# Run on the rented machine (ssh ... 'bash -s' < toon_test.sh): ToonCrafter smoke test on 2 triplets, in the background; log in ~/csc490/logs/toon_test.log
cd ~/csc490/tooncrafter
source ../.venv_toon/bin/activate
rm -rf ../toon_out_test
nohup python -u toon_baseline.py ../atd12k_data --selection selection.json --out ../toon_out_test --limit 2 > ~/csc490/logs/toon_test.log 2>&1 &
echo "started"
