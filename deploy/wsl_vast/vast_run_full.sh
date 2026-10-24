#!/usr/bin/env bash
# usage (from WSL): bash /mnt/c/Users/Adriana/Documents/School/CSC490/vast_run_full.sh SCRIPT_NAME
# Like vast_remote.sh but prints the FULL output of rtx4900/deploy/SCRIPT_NAME (no tail), for set-up scripts whose output matters.
D=/mnt/c/Users/Adriana/Documents/School/CSC490/rtx4900/deploy
ssh -i "$HOME/.ssh/id_ed25519_vast" -p 16260 -o BatchMode=yes root@ssh1.vast.ai "bash -s" < "$D/$1" 2>&1 | grep -v -E "^(Welcome|Have fun)"
