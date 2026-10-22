#!/usr/bin/env bash
# Run from WSL on the local machine: upload the MoG setup scripts (no data, no weights).
D=/mnt/c/Users/Adriana/Documents/School/CSC490
SSHO="-i $HOME/.ssh/id_ed25519_vast -o BatchMode=yes"
scp $SSHO -P 16260 $D/rtx4900/deploy/mog_setup.sh $D/rtx4900/deploy/launch_mog_setup.sh root@ssh1.vast.ai:csc490/rtx4900/deploy/ 2>&1 | grep -v -E "^(Welcome|Have fun)"
echo uploaded
