#!/usr/bin/env bash
# Run on the rented machine (ssh ... 'bash -s' < restart_day1.sh): clean previous day-1 outputs and start the queue in tmux session "day1".
tmux kill-session -t day1 2>/dev/null || true
sleep 2
rm -rf ~/csc490/rtx4900/runs/AMT-*_base_s* ~/csc490/logs/*
grep -c OMP_NUM_THREADS ~/csc490/rtx4900/deploy/run_day1.sh
tmux new-session -d -s day1 "bash ~/csc490/rtx4900/deploy/run_day1.sh > ~/csc490/logs/day1.out 2>&1"
echo started
