#!/usr/bin/env bash
# Run from WSL on the local machine. usage: bash pull_results.sh HOST PORT [USER]
set -euo pipefail
HOST=$1; PORT=$2; USER_=${3:-root}
DST=/mnt/c/Users/Adriana/Documents/School/CSC490/remote_results
SSH="ssh -i $HOME/.ssh/id_ed25519_vast -p $PORT -o StrictHostKeyChecking=accept-new"
mkdir -p $DST/logs $DST/runs
rsync -az -e "$SSH" $USER_@$HOST:~/csc490/logs/ $DST/logs/
rsync -az -e "$SSH" --include='*/' --include='config.json' --include='last.pth' --exclude='*' $USER_@$HOST:~/csc490/rtx4900/runs/ $DST/runs/
echo "pulled to $DST"
