#!/usr/bin/env bash
# Run on the rented machine (ssh ... 'bash -s' < launch_day5.sh)
tmux kill-session -t day5 2>/dev/null || true
tmux new-session -d -s day5 "bash ~/csc490/rtx4900/deploy/run_day5.sh > ~/csc490/logs/day5.out 2>&1"
sleep 1
tmux ls
