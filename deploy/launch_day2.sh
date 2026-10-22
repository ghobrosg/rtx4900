#!/usr/bin/env bash
# Run on the rented machine (ssh ... 'bash -s' < launch_day2.sh): start run_day2.sh in tmux session "day2" (it waits for the day-1 queue by itself).
tmux kill-session -t day2 2>/dev/null || true
tmux new-session -d -s day2 "bash ~/csc490/rtx4900/deploy/run_day2.sh > ~/csc490/logs/day2.out 2>&1"
sleep 1
tmux ls
