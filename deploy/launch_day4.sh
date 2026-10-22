#!/usr/bin/env bash
# Run on the rented machine (ssh ... 'bash -s' < launch_day4.sh)
tmux kill-session -t day4 2>/dev/null || true
tmux new-session -d -s day4 "bash ~/csc490/rtx4900/deploy/run_day4.sh > ~/csc490/logs/day4.out 2>&1"
sleep 1
tmux ls
