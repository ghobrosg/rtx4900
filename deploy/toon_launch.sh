#!/usr/bin/env bash
# Run on the rented machine (ssh ... 'bash -s' < toon_launch.sh): start toon_env.sh in the background and return at once.
nohup bash ~/csc490/rtx4900/deploy/toon_env.sh > ~/csc490/logs/toon_env.log 2>&1 &
echo "started toon_env in the background (log: ~/csc490/logs/toon_env.log)"
