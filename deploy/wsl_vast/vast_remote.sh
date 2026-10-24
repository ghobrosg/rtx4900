#!/usr/bin/env bash
# usage (from WSL): bash /mnt/c/Users/Adriana/Documents/School/CSC490/vast_remote.sh SCRIPT_NAME [WAIT_SECONDS]
# Runs rtx4900/deploy/SCRIPT_NAME on the rented machine through ssh (script fed on stdin), optionally waits, then runs status.sh.
D=/mnt/c/Users/Adriana/Documents/School/CSC490/rtx4900/deploy
SSH="ssh -i $HOME/.ssh/id_ed25519_vast -p 16260 -o BatchMode=yes root@ssh1.vast.ai"
$SSH "bash -s" < "$D/$1" 2>&1 | grep -v -E "^(Welcome|Have fun)" | tail -6
if [ -n "${2:-}" ]; then sleep "$2"; $SSH "bash -s" < "$D/status.sh" 2>&1 | grep -v -E "^(Welcome|Have fun)" | tail -12; fi
