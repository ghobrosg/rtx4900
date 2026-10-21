#!/usr/bin/env bash
# Run from WSL on the local machine. usage: bash sync_up.sh HOST PORT [USER]
# Uploads the code (no .venv, no runs, no caches), the AMT code and ATD-12K ONLY. The Sakuga data (unofficial mirror) is deliberately NOT uploaded.
set -euo pipefail
HOST=$1; PORT=$2; USER_=${3:-root}
SRC=/mnt/c/Users/Adriana/Documents/School/CSC490
SSH="ssh -i $HOME/.ssh/id_ed25519_vast -p $PORT -o StrictHostKeyChecking=accept-new"
$SSH $USER_@$HOST "mkdir -p ~/csc490/rtx4900 ~/csc490/external ~/csc490/atd12k_data ~/csc490/logs"
rsync -az -e "$SSH" --exclude .venv --exclude runs --exclude __pycache__ --exclude '*.pyc' "$SRC/rtx4900/" $USER_@$HOST:~/csc490/rtx4900/
rsync -az -e "$SSH" --exclude __pycache__ "$SRC/external/AMT/" $USER_@$HOST:~/csc490/external/AMT/
rsync -a --info=progress2 -e "$SSH" "$SRC/atd12k_data/" $USER_@$HOST:~/csc490/atd12k_data/
echo "upload done"
