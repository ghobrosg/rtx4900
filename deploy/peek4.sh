#!/usr/bin/env bash
# Run on the rented machine: tail of the three ToonCrafter stage-1 logs
for n in toon_out_test2 toon_out_train_a toon_out_train_b; do echo "== $n"; tail -n 4 ~/csc490/logs/toon_stage1_$n.log | cut -c1-200; done
ps aux | grep toon_baseline_split | grep -v grep | wc -l
