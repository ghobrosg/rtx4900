#!/usr/bin/env bash
# Run on the rented machine: remove the waiting day-4 session (the adversarial arms now run on the local GPU). Does not touch day-3 jobs or the instance.
tmux kill-session -t day4 2>/dev/null || true
tmux ls
