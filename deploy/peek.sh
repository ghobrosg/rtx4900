#!/usr/bin/env bash
# Run on the rented machine: which tmux sessions exist, newest logs, tail of the day-3 queue
tmux ls
ls -t ~/csc490/logs | head -8
tail -n 4 ~/csc490/logs/queue3.log
for f in $(ls -t ~/csc490/logs/*.log | head -2); do echo "== $f"; tail -n 2 "$f" | cut -c1-160; done
