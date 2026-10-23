#!/usr/bin/env bash
# Run ON the rented machine: restart only the ToonCrafter stage-1 process for training half A (it crashed with an out-of-memory error while five other jobs shared the GPU). Resumable.
cd ~/csc490/tooncrafter
source ../.venv_toon/bin/activate
nohup python -u toon_baseline_split.py ../atd12k_data --selection ~/csc490/sel/sel_train_a.json --out ../toon_out_train_a --split train > ~/csc490/logs/toon_stage1_toon_out_train_a.log 2>&1 &
echo "restarted train_a"
