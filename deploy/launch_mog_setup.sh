#!/usr/bin/env bash
# Run on the rented machine (ssh ... 'bash -s' < launch_mog_setup.sh)
tmux kill-session -t mog 2>/dev/null || true
tmux new-session -d -s mog "bash ~/csc490/rtx4900/deploy/mog_setup.sh > ~/csc490/logs/mog_setup.log 2>&1"
sleep 1
tmux ls
