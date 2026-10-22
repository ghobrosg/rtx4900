#!/usr/bin/env bash
# Run on the rented machine (ssh ... 'bash -s' < launch_day3.sh)
tmux kill-session -t day3 2>/dev/null || true
tmux new-session -d -s day3 "bash ~/csc490/rtx4900/deploy/run_day3.sh > ~/csc490/logs/day3.out 2>&1"
sleep 1
tmux ls
