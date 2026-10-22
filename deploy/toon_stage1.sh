#!/usr/bin/env bash
# Run ON the rented machine (ssh ... 'bash -s' < toon_stage1.sh): RESEARCH_LOG.md section 68 stage 1. Three parallel ToonCrafter processes: 100 new test triplets, and 180 train triplets in two halves. Resumable.
cd ~/csc490/tooncrafter
source ../.venv_toon/bin/activate
for job in "test:sel_test2.json:../toon_out_test2" "train:sel_train_a.json:../toon_out_train_a" "train:sel_train_b.json:../toon_out_train_b"; do
  IFS=: read split sel out <<< "$job"
  nohup python -u toon_baseline_split.py ../atd12k_data --selection ~/csc490/sel/$sel --out $out --split $split > ~/csc490/logs/toon_stage1_$(basename $out).log 2>&1 &
done
echo "started toon stage 1"
